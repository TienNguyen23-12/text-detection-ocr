import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.core.models import BoundingBox
from src.evaluation.dataset import DatasetSample, TextAnnotation
from src.evaluation.visualize_steps import DIPStepVisualizer
from src.preprocessing import (
    GaussianDenoisePreprocessor,
    MorphologyCleanupPreprocessor,
    OtsuThresholdPreprocessor,
)

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class DIPStepVisualizerTests(unittest.TestCase):
    def _build_synthetic_document(self) -> np.ndarray:
        canvas = np.full((96, 180, 3), 235, dtype=np.uint8)
        cv2.putText(
            canvas,
            "HCMUTE OCR",
            (12, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (25, 40, 120),
            2,
        )
        return canvas

    def test_collect_step_artifacts_independent_and_sequential_preserve_uint8(
        self,
    ) -> None:
        visualizer = DIPStepVisualizer()
        color_doc = self._build_synthetic_document()

        independent = visualizer.collect_step_artifacts(color_doc, sequential=False)
        self.assertEqual(independent[0].stage_name, "original")
        self.assertEqual(independent[1].stage_name, "hsi_intensity")
        self.assertEqual(len(independent), 2 + len(visualizer.build_default_steps()))

        for artifact in independent:
            self.assertEqual(artifact.image.dtype, np.uint8)
            self.assertEqual(artifact.image.shape[:2], color_doc.shape[:2])

        morph_artifact = next(
            item for item in independent if item.stage_name == "morph_close"
        )
        self.assertEqual(morph_artifact.image.ndim, 2)
        self.assertTrue(
            set(np.unique(morph_artifact.image).tolist()).issubset({0, 255})
        )

        custom_steps = [
            GaussianDenoisePreprocessor(sigma=1.0),
            OtsuThresholdPreprocessor(invert=True),
            MorphologyCleanupPreprocessor(operation="open", kernel_size=(3, 3)),
        ]
        sequential = visualizer.collect_step_artifacts(
            color_doc,
            steps=custom_steps,
            sequential=True,
            include_hsi_intensity=False,
        )
        self.assertEqual(
            [item.stage_name for item in sequential],
            ["original", "gaussian_7", "otsu", "morph_open"],
        )

        gray_doc = cv2.cvtColor(color_doc, cv2.COLOR_BGR2GRAY)
        gray_intensity = visualizer.extract_hsi_intensity(gray_doc)
        np.testing.assert_array_equal(gray_intensity, gray_doc)

    def test_rejects_invalid_inputs(self) -> None:
        visualizer = DIPStepVisualizer()
        with self.assertRaises(ValueError):
            visualizer.collect_step_artifacts(np.array([], dtype=np.uint8))
        with self.assertRaises(ValueError):
            visualizer.save_preprocessing_grid(
                self._build_synthetic_document(),
                Path("unused.png"),
                columns=0,
            )
        with self.assertRaises(ValueError):
            visualizer.save_dataset_distribution([], Path("unused"), dpi=0)

    def test_standardize_samples_transposes_exif_and_resizes_oversized_images(
        self,
    ) -> None:
        visualizer = DIPStepVisualizer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            out_dir = root / "samples"
            raw_dir.mkdir()

            wide_img = Image.new("RGB", (2000, 1000), color=(200, 180, 160))
            exif = wide_img.getexif()
            exif[274] = 6
            wide_img.save(raw_dir / "phone_photo.jpg", exif=exif)

            small_img = Image.new("RGB", (400, 300), color=(100, 120, 140))
            small_img.save(raw_dir / "receipt.png")

            saved = visualizer.standardize_samples(
                raw_dir=raw_dir, output_dir=out_dir, max_side=1280
            )
            self.assertEqual(
                [path.name for path in saved], ["sample_01.jpg", "sample_02.jpg"]
            )

            with Image.open(saved[0]) as first_out:
                self.assertEqual(first_out.size, (640, 1280))
            with Image.open(saved[1]) as second_out:
                self.assertEqual(second_out.size, (400, 300))

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_save_preprocessing_grid_and_he_vs_clahe_create_non_empty_pngs(
        self,
    ) -> None:
        visualizer = DIPStepVisualizer()
        doc = self._build_synthetic_document()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            grid_path = visualizer.save_preprocessing_grid(
                image=doc,
                output_path=out_dir / "dip_steps_grid.png",
                columns=4,
                dpi=100,
            )
            compare_path = visualizer.save_he_vs_clahe_comparison(
                image=doc,
                output_path=out_dir / "he_vs_clahe.png",
                dpi=100,
            )

            for artifact_path in (grid_path, compare_path):
                self.assertTrue(artifact_path.is_file())
                self.assertGreater(artifact_path.stat().st_size, 0)
                with Image.open(artifact_path) as rendered:
                    self.assertEqual(rendered.format, "PNG")
                    self.assertGreater(rendered.width, 0)
                    self.assertGreater(rendered.height, 0)

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_save_dataset_distribution_handles_populated_and_empty_samples(
        self,
    ) -> None:
        visualizer = DIPStepVisualizer()
        samples = [
            DatasetSample(
                image_path=Path("img_1.jpg"),
                gt_path=None,
                split="train",
                width=640,
                height=480,
                extension=".jpg",
                annotations=[
                    TextAnnotation(
                        box=BoundingBox(x_min=10, y_min=10, x_max=50, y_max=30),
                        transcription="TOTAL",
                        legible=True,
                    ),
                    TextAnnotation(
                        box=BoundingBox(x_min=60, y_min=10, x_max=90, y_max=30),
                        transcription="###",
                        legible=False,
                    ),
                ],
                source="icdar2015",
            ),
            DatasetSample(
                image_path=Path("receipt_1.png"),
                gt_path=None,
                split="val",
                width=800,
                height=1200,
                extension=".png",
                annotations=[],
                source="sroie2019",
            ),
            DatasetSample(
                image_path=Path("form_1.png"),
                gt_path=None,
                split="test",
                width=762,
                height=1000,
                extension=".png",
                annotations=[],
                source="funsd",
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            populated_path = visualizer.save_dataset_distribution(
                samples=samples,
                output_dir=Path(tmp) / "populated",
                dpi=100,
            )
            empty_path = visualizer.save_dataset_distribution(
                samples=[],
                output_dir=Path(tmp) / "empty",
                dpi=100,
            )

            for chart_path in (populated_path, empty_path):
                self.assertTrue(chart_path.is_file())
                self.assertGreater(chart_path.stat().st_size, 0)
                with Image.open(chart_path) as rendered:
                    self.assertEqual(rendered.format, "PNG")


if __name__ == "__main__":
    unittest.main()
