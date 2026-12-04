import unittest

import cv2
import numpy as np

from src.preprocessing.augmentation import DocumentAugmentor
from src.preprocessing.binarization import (
    AdaptiveThresholdPreprocessor,
    MorphologyCleanupPreprocessor,
    OtsuThresholdPreprocessor,
)
from src.preprocessing.contrast import (
    ChromaticWatermarkSuppressionPreprocessor,
    ClaheContrastPreprocessor,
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
from src.preprocessing.geometry import DeskewPreprocessor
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

    def test_chromatic_watermark_suppression_clears_red_stamp_and_keeps_black_text(
        self,
    ) -> None:
        receipt = np.full((80, 180, 3), 235, dtype=np.uint8)
        cv2.putText(
            receipt,
            "33,000.00",
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (25, 25, 25),
            2,
        )
        cv2.rectangle(receipt, (125, 20), (165, 60), (70, 75, 230), -1)

        processor = ChromaticWatermarkSuppressionPreprocessor()
        cleaned = processor.process(receipt)

        self.assertEqual(cleaned.shape, receipt.shape)
        self.assertEqual(cleaned.dtype, np.uint8)
        stamp_region = cleaned[25:55, 130:160]
        self.assertGreater(float(stamp_region.mean()), 200.0)
        self.assertLess(float(cleaned[30:55, 12:110].min()), 60.0)

        gray = np.full((32, 32), 180, dtype=np.uint8)
        self.assertTrue(np.array_equal(processor.process(gray), gray))

    def test_chromatic_watermark_suppression_preserves_cleartype_and_highlighted_text(
        self,
    ) -> None:
        screenshot = np.full((80, 220, 3), 255, dtype=np.uint8)
        screenshot[45:72, 10:210] = (250, 240, 175)
        cv2.putText(
            screenshot,
            "Question A",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (25, 25, 25),
            1,
        )
        screenshot[16:32, 15] = (120, 165, 235)
        cv2.putText(
            screenshot,
            "Option D",
            (16, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            1,
        )

        cleaned = ChromaticWatermarkSuppressionPreprocessor().process(screenshot)

        self.assertLess(int(cleaned[12:34, 16:140].min()), 50)
        self.assertLess(int(cleaned[46:70, 16:140].min()), 50)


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
        restorer = AdaptiveBlurSharpnessPreprocessor(blur_laplacian_threshold=200.0)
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
            blur_laplacian_threshold=100.0
        ).process(crisp)
        np.testing.assert_array_equal(preserved, crisp)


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


if __name__ == "__main__":
    unittest.main()
