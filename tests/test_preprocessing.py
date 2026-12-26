import unittest

import cv2
import numpy as np

from src.preprocessing.augmentation import DocumentAugmentor
from src.preprocessing.binarization import (
    AdaptiveThresholdPreprocessor,
    MorphologyCleanupPreprocessor,
    OtsuThresholdPreprocessor,
    compute_isodata_threshold,
    iterate_isodata_threshold,
)
from src.preprocessing.contrast import (
    ClaheContrastPreprocessor,
    FlatFieldPreprocessor,
    GammaContrastPreprocessor,
    HistogramEqualizationPreprocessor,
    HomomorphicIlluminationPreprocessor,
    UnsharpMaskPreprocessor,
)
from src.preprocessing.denoise import (
    AdaptiveMedianDenoisePreprocessor,
    GaussianDenoisePreprocessor,
    MedianDenoisePreprocessor,
)
from src.preprocessing.geometry import DeskewPreprocessor, ResizeLongSidePreprocessor
from src.preprocessing.presets import (
    DEFAULT_OCR_SKIP_STAGES,
    build_default_dip_preprocessors,
)
from src.preprocessing.restoration import (
    AdaptiveBlurSharpnessPreprocessor,
    WienerDeblurPreprocessor,
)


class DenoiseTests(unittest.TestCase):
    def test_median_denoise_suppresses_salt_and_pepper_impulses(self) -> None:
        clean = np.full((32, 32), 120, dtype=np.uint8)
        noisy = clean.copy()
        noisy[5, 5] = 255
        noisy[15, 20] = 0

        denoiser = MedianDenoisePreprocessor(kernel_size=3)
        output = denoiser.process(noisy)

        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(output.shape, noisy.shape)
        self.assertEqual(int(output[5, 5]), 120)
        self.assertEqual(int(output[15, 20]), 120)

    def test_gaussian_denoise_follows_six_sigma_rule_and_preserves_color_shape(
        self,
    ) -> None:
        bgr = np.full((24, 24, 3), 100, dtype=np.uint8)
        bgr[:, 12:, 2] = 200
        denoiser = GaussianDenoisePreprocessor(sigma=1.0)
        output = denoiser.process(bgr)

        self.assertEqual(denoiser.kernel_size, 7)
        self.assertEqual(output.shape, bgr.shape)
        self.assertEqual(output.dtype, np.uint8)

    def test_denoise_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            MedianDenoisePreprocessor(kernel_size=4)
        with self.assertRaises(ValueError):
            GaussianDenoisePreprocessor(sigma=0.0)
        with self.assertRaises(ValueError):
            GaussianDenoisePreprocessor(sigma=1.0, kernel_size=4)
        with self.assertRaises(ValueError):
            AdaptiveMedianDenoisePreprocessor(max_kernel_size=6)

    def test_adaptive_median_removes_impulses_and_preserves_uncorrupted_pixels(
        self,
    ) -> None:
        clean = np.tile(np.linspace(80, 180, 32, dtype=np.uint8), (32, 1))
        noisy = clean.copy()
        noisy[5:7, 5:7] = 255
        noisy[20, 20] = 0

        denoiser = AdaptiveMedianDenoisePreprocessor(max_kernel_size=7)
        output = denoiser.process(noisy)

        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(output.shape, noisy.shape)
        self.assertLess(abs(int(output[5, 5]) - int(clean[5, 5])), 15)
        self.assertLess(abs(int(output[20, 20]) - int(clean[20, 20])), 15)
        self.assertEqual(int(output[16, 15]), int(clean[16, 15]))


class ContrastTests(unittest.TestCase):
    def test_clahe_skips_images_whose_local_text_contrast_is_already_wide(
        self,
    ) -> None:
        crisp_text = np.full((64, 64), 230, dtype=np.uint8)
        crisp_text[:, ::4] = 40
        faint_text = np.full((64, 64), 105, dtype=np.uint8)
        faint_text[:, ::4] = 90
        clahe = ClaheContrastPreprocessor(
            clip_limit=2.0, tile_grid_size=(4, 4), skip_local_dynamic_range=85.0
        )

        np.testing.assert_array_equal(clahe.process(crisp_text), crisp_text)
        self.assertFalse(np.array_equal(clahe.process(faint_text), faint_text))

        with self.assertRaises(ValueError):
            ClaheContrastPreprocessor(skip_local_dynamic_range=0.0)

    def test_clahe_runs_on_faint_text_beside_dark_background(self) -> None:
        receipt_on_desk = np.full((64, 64), 20, dtype=np.uint8)
        receipt_on_desk[:, 32:] = 235
        receipt_on_desk[:, 32::4] = 215
        clahe = ClaheContrastPreprocessor(
            clip_limit=2.0, tile_grid_size=(4, 4), skip_local_dynamic_range=85.0
        )

        global_low, global_high = np.percentile(receipt_on_desk, (2.0, 98.0))
        self.assertGreaterEqual(float(global_high - global_low), 85.0)
        self.assertFalse(
            np.array_equal(clahe.process(receipt_on_desk), receipt_on_desk)
        )

    def test_skipped_step_returns_color_image_without_round_trip_drift(
        self,
    ) -> None:
        color = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        clahe = ClaheContrastPreprocessor(
            clip_limit=2.0, tile_grid_size=(4, 4), skip_local_dynamic_range=1.0
        )

        output = clahe.process(color)

        np.testing.assert_array_equal(output, color)
        self.assertIsNot(output, color)

    def test_histogram_equalization_and_clahe_expand_low_contrast_dynamic_range(
        self,
    ) -> None:
        low_contrast = np.zeros((40, 40, 3), dtype=np.uint8)
        low_contrast[:, :] = (90, 90, 90)
        low_contrast[10:30, 10:30] = (105, 105, 105)

        he = HistogramEqualizationPreprocessor()
        he_output = he.process(low_contrast)
        self.assertEqual(he_output.shape, low_contrast.shape)
        self.assertEqual(he_output.dtype, np.uint8)
        self.assertGreater(
            int(he_output.max() - he_output.min()),
            int(low_contrast.max() - low_contrast.min()),
        )

        clahe = ClaheContrastPreprocessor(clip_limit=3.0, tile_grid_size=(4, 4))
        output = clahe.process(low_contrast)

        self.assertEqual(output.shape, low_contrast.shape)
        self.assertEqual(output.dtype, np.uint8)
        self.assertGreater(
            int(output.max() - output.min()),
            int(low_contrast.max() - low_contrast.min()),
        )

    def test_homomorphic_handles_uneven_illumination_and_flat_image(self) -> None:
        _y_coords, x_coords = np.mgrid[0:32, 0:32]
        illumination = 0.2 + 0.8 * (x_coords / 31.0)
        reflectance = np.full((32, 32), 200.0)
        reflectance[10:22, 8:24] = 60.0
        uneven = np.clip(illumination * reflectance, 0, 255).astype(np.uint8)

        homomorphic = HomomorphicIlluminationPreprocessor(
            gamma_low=0.5, gamma_high=1.5, cutoff=8.0
        )
        output = homomorphic.process(uneven)

        self.assertEqual(output.shape, uneven.shape)
        self.assertEqual(output.dtype, np.uint8)

        flat = np.full((16, 16), 128, dtype=np.uint8)
        flat_out = homomorphic.process(flat)
        np.testing.assert_array_equal(flat_out, flat)

    def test_homomorphic_keeps_borders_free_of_ringing(self) -> None:
        page = np.full((96, 160), 210, dtype=np.uint8)
        page[40:56, 50:110] = 50

        output = HomomorphicIlluminationPreprocessor(
            gamma_low=0.5, gamma_high=1.5, cutoff=30.0
        ).process(page)

        corners = np.concatenate(
            [
                output[:8, :8].ravel(),
                output[:8, -8:].ravel(),
                output[-8:, :8].ravel(),
                output[-8:, -8:].ravel(),
            ]
        ).astype(np.float32)
        ink = float(output[44:52, 60:100].mean())
        self.assertLess(float(corners.std()), 12.0)
        self.assertGreater(float(corners.mean()) - ink, 80.0)

    def test_unsharp_mask_and_highboost_increase_edge_contrast(self) -> None:
        edge = np.full((32, 32), 80, dtype=np.uint8)
        edge[:, 16:] = 180
        soft_edge = cv2.GaussianBlur(edge, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT)

        unsharp = UnsharpMaskPreprocessor(sigma=1.0, weight_k=1.0)
        highboost = UnsharpMaskPreprocessor(sigma=1.0, weight_k=1.8)
        sharpened = unsharp.process(soft_edge)
        boosted = highboost.process(soft_edge)

        self.assertEqual(unsharp.name, "unsharp_mask")
        self.assertEqual(highboost.name, "highboost")
        self.assertEqual(sharpened.dtype, np.uint8)
        self.assertGreaterEqual(
            int(sharpened.max() - sharpened.min()),
            int(soft_edge.max() - soft_edge.min()),
        )
        self.assertGreaterEqual(
            int(boosted.max() - boosted.min()), int(sharpened.max() - sharpened.min())
        )

    def test_gamma_transformation_brightens_dark_and_darkens_bright(self) -> None:
        midtone = np.full((24, 24, 3), 100, dtype=np.uint8)
        brighter = GammaContrastPreprocessor(gamma=0.5).process(midtone)
        darker = GammaContrastPreprocessor(gamma=2.0).process(midtone)

        self.assertEqual(brighter.shape, midtone.shape)
        self.assertEqual(brighter.dtype, np.uint8)
        self.assertGreater(float(brighter.mean()), float(midtone.mean()))
        self.assertLess(float(darker.mean()), float(midtone.mean()))
        with self.assertRaises(ValueError):
            GammaContrastPreprocessor(gamma=0.0)


class RestorationTests(unittest.TestCase):
    def test_wiener_deblur_reduces_motion_blur_error_and_validates_params(self) -> None:
        clean = np.full((64, 128), 230, dtype=np.uint8)
        cv2.putText(clean, "OCR", (18, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 30, 3)

        blurred = DocumentAugmentor().add_motion_blur(
            clean, kernel_size=7, angle_deg=0.0
        )
        restored = WienerDeblurPreprocessor(
            kernel_size=7, angle_deg=0.0, noise_ratio_k=0.01
        ).process(blurred)

        blurred_mse = float(
            np.mean((blurred.astype(np.float32) - clean.astype(np.float32)) ** 2)
        )
        restored_mse = float(
            np.mean((restored.astype(np.float32) - clean.astype(np.float32)) ** 2)
        )

        self.assertEqual(restored.shape, clean.shape)
        self.assertEqual(restored.dtype, np.uint8)
        self.assertLess(restored_mse, blurred_mse)

        tiny = np.full((4, 4), 100, dtype=np.uint8)
        tiny_out = WienerDeblurPreprocessor(kernel_size=5).process(tiny)
        self.assertEqual(tiny_out.shape, tiny.shape)

        with self.assertRaises(ValueError):
            WienerDeblurPreprocessor(kernel_size=4)
        with self.assertRaises(ValueError):
            WienerDeblurPreprocessor(noise_ratio_k=0.0)

    def test_adaptive_blur_sharpness_sharpens_blur_and_denoises_impulses(
        self,
    ) -> None:
        clean = np.full((64, 160), 230, dtype=np.uint8)
        cv2.putText(clean, "TOEIC 675", (15, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 25, 2)
        blurred = cv2.GaussianBlur(clean, (7, 7), 1.8)
        restorer = AdaptiveBlurSharpnessPreprocessor(blur_sharpness_threshold=0.2)
        restored = restorer.process(blurred)

        blur_lap = float(cv2.Laplacian(blurred, cv2.CV_32F).var())
        restored_lap = float(cv2.Laplacian(restored, cv2.CV_32F).var())
        self.assertGreater(restored_lap, blur_lap)

        noisy = np.full((64, 64), 140, dtype=np.uint8)
        noisy[::4, ::4] = 255
        noisy[2::4, 2::4] = 0
        denoised = restorer.process(noisy)
        self.assertLess(int(denoised.max() - denoised.min()), 255)

        crisp = np.full((64, 160), 235, dtype=np.uint8)
        cv2.putText(
            crisp, "079206016519", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 1
        )
        preserved = AdaptiveBlurSharpnessPreprocessor(
            blur_sharpness_threshold=0.2
        ).process(crisp)
        np.testing.assert_array_equal(preserved, crisp)

    def test_adaptive_blur_sharpness_decision_is_resolution_invariant(self) -> None:
        crisp = np.full((64, 160), 235, dtype=np.uint8)
        cv2.putText(
            crisp, "079206016519", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 1
        )
        upscaled = cv2.resize(
            crisp, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC
        )
        restorer = AdaptiveBlurSharpnessPreprocessor(
            blur_sharpness_threshold=1.0, measurement_long_side=160
        )

        np.testing.assert_array_equal(restorer.process(crisp), crisp)
        np.testing.assert_array_equal(restorer.process(upscaled), upscaled)

        with self.assertRaises(ValueError):
            AdaptiveBlurSharpnessPreprocessor(measurement_long_side=0)

    def test_adaptive_blur_sharpness_decision_is_contrast_invariant(self) -> None:
        crisp = np.full((64, 160), 235, dtype=np.uint8)
        cv2.putText(
            crisp, "079206016519", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 1
        )
        low_contrast = (crisp.astype(np.float32) * 0.5 + 10.0).astype(np.uint8)
        restorer = AdaptiveBlurSharpnessPreprocessor(blur_sharpness_threshold=1.0)

        np.testing.assert_array_equal(restorer.process(crisp), crisp)
        np.testing.assert_array_equal(restorer.process(low_contrast), low_contrast)

    def test_adaptive_restore_suppresses_gaussian_noise_but_keeps_clean_text(
        self,
    ) -> None:
        clean = np.full((96, 256), 235, dtype=np.uint8)
        cv2.putText(
            clean, "TOEIC 675 HCMUTE", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 25, 2
        )
        noise = np.random.default_rng(7).normal(0.0, 18.0, clean.shape)
        noisy = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        restorer = AdaptiveBlurSharpnessPreprocessor()

        np.testing.assert_array_equal(restorer.process(clean), clean)
        denoised = restorer.process(noisy)
        error_before = float(np.mean(np.abs(noisy.astype(np.float32) - clean)))
        error_after = float(np.mean(np.abs(denoised.astype(np.float32) - clean)))
        self.assertLess(error_after, 0.75 * error_before)

        with self.assertRaises(ValueError):
            AdaptiveBlurSharpnessPreprocessor(gaussian_noise_sigma_threshold=0.0)

    def test_adaptive_restore_selects_filter_by_noise_type(self) -> None:
        clean = np.full((96, 256), 235, dtype=np.uint8)
        cv2.putText(
            clean, "TOEIC 675 HCMUTE", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 25, 2
        )
        rng = np.random.default_rng(7)
        gaussian_noisy = np.clip(
            clean.astype(np.float32) + rng.normal(0.0, 18.0, clean.shape), 0, 255
        ).astype(np.uint8)
        impulse_noisy = clean.copy()
        impulse_noisy[rng.random(clean.shape) < 0.03] = 0
        restorer = AdaptiveBlurSharpnessPreprocessor(gaussian_denoise_sigma=0.5)

        np.testing.assert_array_equal(
            restorer.process(gaussian_noisy),
            GaussianDenoisePreprocessor(sigma=0.5).process(gaussian_noisy),
        )
        np.testing.assert_array_equal(
            restorer.process(impulse_noisy),
            MedianDenoisePreprocessor(kernel_size=3).process(impulse_noisy),
        )

        with self.assertRaises(ValueError):
            AdaptiveBlurSharpnessPreprocessor(gaussian_denoise_sigma=0.0)


class BinarizationAndMorphologyTests(unittest.TestCase):
    def test_otsu_and_adaptive_produce_binary_uint8_masks(self) -> None:
        img = np.full((32, 32), 230, dtype=np.uint8)
        img[8:24, 8:24] = 30

        otsu = OtsuThresholdPreprocessor(invert=True)
        otsu_mask = otsu.process(img)
        self.assertEqual(otsu_mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(otsu_mask).tolist()), {0, 255})
        self.assertEqual(int(otsu_mask[16, 16]), 255)

        adaptive = AdaptiveThresholdPreprocessor(block_size=11, c_offset=2, invert=True)
        adaptive_mask = adaptive.process(img)
        self.assertEqual(adaptive_mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(adaptive_mask).tolist()).issubset({0, 255}))

    def test_isodata_matches_worked_example_from_course_slides(self) -> None:
        histogram = np.array([0.09, 0.2, 0.1, 0.06, 0.06, 0.08, 0.35, 0.04, 0.01, 0.01])
        threshold = iterate_isodata_threshold(histogram, initial_threshold=5.0)
        self.assertAlmostEqual(threshold, 3.54, places=2)

    def test_isodata_separates_two_intensity_groups(self) -> None:
        img = np.full((32, 32), 200, dtype=np.uint8)
        img[8:16, 8:16] = 40
        self.assertAlmostEqual(compute_isodata_threshold(img), 120.0, places=3)

    def test_isodata_returns_the_level_of_a_flat_image(self) -> None:
        for level in (0, 90, 255):
            flat = np.full((16, 16), level, dtype=np.uint8)
            self.assertAlmostEqual(compute_isodata_threshold(flat), float(level))

    def test_isodata_rejects_empty_histogram(self) -> None:
        with self.assertRaises(ValueError):
            iterate_isodata_threshold(np.zeros(256), initial_threshold=10.0)

    def test_morphology_cleanup_removes_isolated_specks(self) -> None:
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[10:20, 10:20] = 255
        mask[2, 2] = 255

        opener = MorphologyCleanupPreprocessor(operation="open", kernel_size=(3, 3))
        cleaned = opener.process(mask)
        self.assertEqual(int(cleaned[2, 2]), 0)
        self.assertEqual(int(cleaned[15, 15]), 255)

    def test_morphology_rejects_unknown_operation(self) -> None:
        with self.assertRaises(ValueError):
            MorphologyCleanupPreprocessor(operation="unknown")


class GeometryTests(unittest.TestCase):
    def test_deskew_corrects_rotated_text_block_and_handles_blank_image(self) -> None:
        canvas = np.full((120, 260), 255, dtype=np.uint8)
        cv2.putText(
            canvas, "HCMUTE TEXT OCR", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2
        )
        deskewer = DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0)

        for rotation_deg in (12.0, -12.0):
            matrix = cv2.getRotationMatrix2D((130, 60), rotation_deg, 1.0)
            skewed = cv2.warpAffine(canvas, matrix, (260, 120), borderValue=255)
            corrected = deskewer.process(skewed)

            self.assertEqual(corrected.shape, skewed.shape)
            self.assertEqual(corrected.dtype, np.uint8)
            self.assertLess(
                abs(deskewer.estimate_skew_angle(corrected)),
                abs(deskewer.estimate_skew_angle(skewed)),
            )

        blank = np.full((40, 40), 255, dtype=np.uint8)
        np.testing.assert_array_equal(deskewer.process(blank), blank)

    def test_deskew_ignores_dark_desk_borders_on_tilted_document(self) -> None:
        base = np.full((240, 480, 3), 230, dtype=np.uint8)
        base[:, :70] = (30, 30, 30)
        base[190:, :] = (40, 40, 40)
        cv2.putText(
            base, "Nguyen Thanh Tien", (120, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 20, 2
        )
        cv2.putText(
            base, "079206016519", (120, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 20, 2
        )
        matrix = cv2.getRotationMatrix2D((240, 120), 7.0, 1.0)
        tilted = cv2.warpAffine(base, matrix, (480, 240), borderValue=(25, 25, 25))

        deskewer = DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0)
        detected_angle = deskewer.estimate_skew_angle(tilted)
        self.assertGreater(abs(detected_angle), 4.0)

        corrected = deskewer.process(tilted)
        self.assertLess(abs(deskewer.estimate_skew_angle(corrected)), 1.5)

    def test_deskew_transform_maps_source_pixels_onto_corrected_text(self) -> None:
        canvas = np.full((200, 400), 255, dtype=np.uint8)
        cv2.putText(
            canvas,
            "HCMUTE TEXT OCR DIP",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            0,
            3,
        )
        matrix = cv2.getRotationMatrix2D((200, 100), 9.0, 1.0)
        skewed = cv2.warpAffine(canvas, matrix, (400, 200), borderValue=255)
        deskewer = DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0)

        corrected, transform = deskewer.process_with_transform(skewed)

        self.assertIsNotNone(transform)
        self.assertEqual(transform.shape, (3, 3))
        np.testing.assert_array_equal(corrected, deskewer.process(skewed))
        ys, xs = np.nonzero(skewed < 100)
        points = np.stack([xs, ys, np.ones_like(xs)]).astype(np.float64)
        mapped = transform @ points
        map_x = np.round(mapped[0]).astype(int)
        map_y = np.round(mapped[1]).astype(int)
        inside = (map_x >= 0) & (map_x < 400) & (map_y >= 0) & (map_y < 200)
        dark_ratio = float(np.mean(corrected[map_y[inside], map_x[inside]] < 160))
        self.assertGreater(dark_ratio, 0.9)

    def test_deskew_transform_is_none_when_image_is_left_unrotated(self) -> None:
        blank = np.full((40, 40), 255, dtype=np.uint8)
        corrected, transform = DeskewPreprocessor().process_with_transform(blank)

        self.assertIsNone(transform)
        np.testing.assert_array_equal(corrected, blank)


class FlatFieldTests(unittest.TestCase):
    def _page(self, height: int = 240, width: int = 320) -> np.ndarray:
        page = np.full((height, width), 220, dtype=np.uint8)
        for row in range(20, height - 10, 30):
            page[row : row + 6, 10 : width - 10] = 40
        return page

    def _shadowed(self, page: np.ndarray) -> np.ndarray:
        ramp = np.linspace(0.25, 1.0, page.shape[1], dtype=np.float32)
        return (page.astype(np.float32) * ramp).astype(np.uint8)

    def test_flattens_paper_brightness_on_shadowed_page(self) -> None:
        shadowed = self._shadowed(self._page())

        output = FlatFieldPreprocessor().process(shadowed)

        self.assertGreater(int(shadowed[5, -20]) - int(shadowed[5, 20]), 100)
        self.assertLess(abs(int(output[5, -20]) - int(output[5, 20])), 15)
        self.assertGreater(int(output[5, 20]), 230)
        self.assertLess(int(output[22, 20]), 80)

    def test_leaves_evenly_lit_page_unchanged(self) -> None:
        page = self._page()

        output = FlatFieldPreprocessor().process(page)

        np.testing.assert_array_equal(output, page)

    def test_leaves_page_on_dark_desk_unchanged(self) -> None:
        photo = cv2.copyMakeBorder(
            self._page(), 60, 60, 80, 80, cv2.BORDER_CONSTANT, value=40
        )

        output = FlatFieldPreprocessor().process(photo)

        np.testing.assert_array_equal(output, photo)

    def test_leaves_light_text_on_dark_background_unchanged(self) -> None:
        inverted = 255 - self._page()
        inverted[:, 160:] = 20

        output = FlatFieldPreprocessor().process(inverted)

        np.testing.assert_array_equal(output, inverted)

    def test_keeps_shape_of_images_larger_than_reference_side(self) -> None:
        shadowed = self._shadowed(self._page(1800, 2400))

        output = FlatFieldPreprocessor().process(shadowed)

        self.assertEqual(output.shape, shadowed.shape)
        self.assertLess(abs(int(output[5, -40]) - int(output[5, 40])), 15)

    def test_rejects_invalid_parameters(self) -> None:
        for kwargs in (
            {"min_unevenness": -0.1},
            {"kernel_size": 30},
            {"reference_long_side": 0},
            {"max_background_step": 0.0},
        ):
            with self.assertRaises(ValueError):
                FlatFieldPreprocessor(**kwargs)


class ResizeLongSideTests(unittest.TestCase):
    def test_shrinks_oversized_image_keeping_aspect_ratio_and_reports_scale(
        self,
    ) -> None:
        photo = np.full((2400, 1346, 3), 200, dtype=np.uint8)

        resized, transform = ResizeLongSidePreprocessor(
            max_long_side=1200
        ).process_with_transform(photo)

        self.assertEqual(resized.shape, (1200, 673, 3))
        self.assertEqual(resized.dtype, np.uint8)
        np.testing.assert_allclose(transform, np.diag([0.5, 0.5, 1.0]))

    def test_leaves_image_within_limit_untouched(self) -> None:
        image = np.arange(64 * 48, dtype=np.uint8).reshape((48, 64))

        output, transform = ResizeLongSidePreprocessor(
            max_long_side=64
        ).process_with_transform(image)

        np.testing.assert_array_equal(output, image)
        self.assertIsNone(transform)
        self.assertIsNot(output, image)

    def test_enlarges_undersized_image_and_reports_scale(self) -> None:
        thumbnail = np.full((320, 240, 3), 200, dtype=np.uint8)

        resized, transform = ResizeLongSidePreprocessor(
            max_long_side=1200, min_long_side=640
        ).process_with_transform(thumbnail)

        self.assertEqual(resized.shape, (640, 480, 3))
        self.assertEqual(resized.dtype, np.uint8)
        np.testing.assert_allclose(transform, np.diag([2.0, 2.0, 1.0]))

    def test_rejects_invalid_limits(self) -> None:
        for limits in (
            {"max_long_side": 0},
            {"min_long_side": -1},
            {"max_long_side": 600, "min_long_side": 640},
        ):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                ResizeLongSidePreprocessor(**limits)


class DipPresetTests(unittest.TestCase):
    def test_default_dip_chain_orders_geometry_first_and_skip_stages_exist(
        self,
    ) -> None:
        names = [step.name for step in build_default_dip_preprocessors()]

        self.assertEqual(
            names, ["resize", "deskew", "flat_field", "adaptive_restore", "clahe"]
        )
        self.assertTrue(set(DEFAULT_OCR_SKIP_STAGES).issubset(names))

    def test_default_resize_enlarges_thumbnails_but_not_video_frames(self) -> None:
        resize_step = build_default_dip_preprocessors()[0]
        expected_long_sides = {(272, 240): 640, (360, 640): 640, (1000, 754): 1000}

        for (height, width), expected in expected_long_sides.items():
            with self.subTest(height=height, width=width):
                resized = resize_step.process(
                    np.full((height, width, 3), 200, dtype=np.uint8)
                )
                self.assertEqual(max(resized.shape[:2]), expected)
        self.assertNotIn("flat_field", DEFAULT_OCR_SKIP_STAGES)


if __name__ == "__main__":
    unittest.main()
