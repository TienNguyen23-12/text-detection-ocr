import csv
import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.core.models import BoundingBox
from src.evaluation.dataset import DatasetSample, TextAnnotation
from src.pipeline.config_loader import deep_merge_dicts, load_merged_config
from src.pipeline.train_text_cnn import (
    EpochMetrics,
    TextPatchDatasetBuilder,
    TextRegionCNNTrainer,
    TrainingConfig,
    compute_box_iou,
    load_dataset_splits_from_config,
    plot_training_history,
    save_history_csv,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def _write_synthetic_sample(
    root: Path,
    stem: str,
    text: str,
    box: BoundingBox,
) -> DatasetSample:
    image = np.full((120, 240, 3), 240, dtype=np.uint8)
    cv2.putText(
        image,
        text,
        (box.x_min + 4, box.y_max - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (15, 15, 15),
        2,
    )
    image_path = root / f"{stem}.png"
    cv2.imwrite(str(image_path), image)
    return DatasetSample(
        image_path=image_path,
        gt_path=None,
        split="train",
        width=240,
        height=120,
        extension=".png",
        annotations=[TextAnnotation(box=box, transcription=text, legible=True)],
        source="icdar2015",
    )


class ConfigLoaderTests(unittest.TestCase):
    def test_deep_merge_dicts_merges_nested_keys_without_mutating_inputs(self) -> None:
        base = {
            "project": {"name": "ocr", "demo": "PyQt6"},
            "training": {"epochs": 10, "batch_size": 16},
        }
        override = {
            "project": {"name": "ocr-kaggle"},
            "training": {"epochs": 30},
            "paths": {"output_dir": "/kaggle/working/outputs"},
        }

        merged = deep_merge_dicts(base, override)

        self.assertEqual(merged["project"], {"name": "ocr-kaggle", "demo": "PyQt6"})
        self.assertEqual(merged["training"], {"epochs": 30, "batch_size": 16})
        self.assertEqual(merged["paths"], {"output_dir": "/kaggle/working/outputs"})
        self.assertEqual(base["project"]["name"], "ocr")

    def test_load_merged_config_combines_default_and_kaggle_configs(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        merged = load_merged_config(
            base_config_path=repo_root / "configs" / "default.yaml",
            override_config_path=repo_root / "configs" / "kaggle.yaml",
            overrides={"training": {"epochs": 5}},
        )

        self.assertEqual(merged["project"]["environment"], "kaggle")
        self.assertEqual(merged["preprocessing"]["clahe_clip_limit"], 2.0)
        self.assertEqual(merged["training"]["epochs"], 5)
        self.assertEqual(merged["training"]["patch_size"], [32, 64])
        self.assertEqual(len(merged["datasets"]), 10)

        training_cfg = TrainingConfig.from_config_dict(merged)
        self.assertEqual(training_cfg.epochs, 5)
        self.assertEqual(training_cfg.batch_size, 128)
        self.assertEqual(training_cfg.hard_negatives_per_image, 2)
        self.assertEqual(training_cfg.max_patches_per_source, 150000)
        self.assertEqual(training_cfg.num_workers, 0)
        self.assertEqual(training_cfg.io_workers, 8)
        self.assertEqual(training_cfg.patch_size, (32, 64))
        self.assertEqual(training_cfg.seed, 42)

    def test_load_dataset_splits_from_config_splits_local_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            img_dir = root / "images"
            gt_dir = root / "gt"
            img_dir.mkdir(parents=True)
            gt_dir.mkdir(parents=True)
            for idx in range(6):
                image = np.full((100, 180, 3), 240, dtype=np.uint8)
                cv2.imwrite(str(img_dir / f"img_{idx}.png"), image)
                (gt_dir / f"gt_img_{idx}.txt").write_text(
                    "10,10,80,10,80,40,10,40,HELLO\n", encoding="utf-8"
                )

            cfg = {
                "datasets": [{"name": "icdar2015", "root": str(root)}],
                "dataset": {
                    "train_ratio": 0.5,
                    "val_ratio": 0.25,
                    "test_ratio": 0.25,
                    "seed": 7,
                },
            }
            train_samples, val_samples, test_samples = load_dataset_splits_from_config(
                cfg
            )

        self.assertEqual(len(train_samples), 3)
        self.assertEqual(len(val_samples), 2)
        self.assertEqual(len(test_samples), 1)


class PatchExtractionAndArtifactTests(unittest.TestCase):
    def test_compute_box_iou_handles_disjoint_and_identical_boxes(self) -> None:
        box_a = BoundingBox(x_min=10, y_min=10, x_max=50, y_max=40)
        box_b = BoundingBox(x_min=60, y_min=50, x_max=90, y_max=80)

        self.assertAlmostEqual(compute_box_iou(box_a, box_a), 1.0, places=5)
        self.assertAlmostEqual(compute_box_iou(box_a, box_b), 0.0, places=5)

    def test_extract_patches_builds_balanced_normalized_text_and_nontext_patches(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            sample = _write_synthetic_sample(
                tmp_root,
                "doc_01",
                "HCMUTE",
                BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60),
            )
            builder = TextPatchDatasetBuilder()
            patches = builder.extract_patches(
                samples=[sample],
                patch_size=(32, 64),
                roi_padding_px=2,
                negatives_per_image=2,
                max_negative_iou=0.1,
                seed=42,
                augment_positives=True,
            )

        positives = [item for item in patches if item.label == 1]
        negatives = [item for item in patches if item.label == 0]
        self.assertEqual(len(positives), 2)
        self.assertEqual(len(negatives), 2)
        for patch_item in patches:
            self.assertEqual(patch_item.image.shape, (1, 32, 64))
            self.assertEqual(patch_item.image.dtype, np.float32)
            self.assertGreaterEqual(float(patch_item.image.min()), 0.0)
            self.assertLessEqual(float(patch_item.image.max()), 1.0)

    def test_extract_uint8_patches_supports_hard_negatives_and_source_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            sample_a = _write_synthetic_sample(
                tmp_root,
                "doc_a",
                "HCMUTE",
                BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60),
            )
            sample_b = _write_synthetic_sample(
                tmp_root,
                "doc_b",
                "INVOICE",
                BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60),
            )
            builder = TextPatchDatasetBuilder()
            captured = io.StringIO()
            with redirect_stdout(captured):
                images_u8, labels = builder.extract_uint8_patches(
                    samples=[sample_a, sample_b],
                    patch_size=(32, 64),
                    roi_padding_px=2,
                    negatives_per_image=2,
                    hard_negatives_per_image=2,
                    max_negative_iou=0.1,
                    max_patches_per_source=4,
                    seed=42,
                    augment_positives=False,
                    progress_interval=1,
                    progress_label="train",
                )

        output = captured.getvalue()
        self.assertIn("[train] Processed 1/2 images", output)
        self.assertIn("[train] Ready: 4 patches", output)
        self.assertEqual(images_u8.dtype, np.uint8)
        self.assertEqual(images_u8.shape, (4, 1, 32, 64))
        self.assertEqual(labels.shape, (4,))
        self.assertGreaterEqual(int((labels == 1).sum()), 1)
        self.assertGreaterEqual(int((labels == 0).sum()), 1)

    def test_extract_uint8_patches_parallel_io_matches_single_thread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            samples = [
                _write_synthetic_sample(
                    tmp_root,
                    f"doc_{idx}",
                    "TEXT",
                    BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60),
                )
                for idx in range(20)
            ]
            builder = TextPatchDatasetBuilder()
            seq_x, seq_y = builder.extract_uint8_patches(
                samples=samples,
                patch_size=(32, 64),
                negatives_per_image=1,
                seed=11,
                io_workers=1,
            )
            par_x, par_y = builder.extract_uint8_patches(
                samples=samples,
                patch_size=(32, 64),
                negatives_per_image=1,
                seed=11,
                io_workers=4,
            )

        self.assertTrue(np.array_equal(seq_x, par_x))
        self.assertTrue(np.array_equal(seq_y, par_y))

    def test_save_history_csv_writes_expected_columns_and_rows(self) -> None:
        history = [
            EpochMetrics(
                epoch=1,
                train_loss=0.65,
                train_accuracy=0.6,
                val_loss=0.55,
                val_accuracy=0.75,
            ),
            EpochMetrics(
                epoch=2,
                train_loss=0.42,
                train_accuracy=0.85,
                val_loss=0.38,
                val_accuracy=0.9,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = save_history_csv(history, Path(tmp_dir) / "history.csv")
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["epoch"], "1")
        self.assertAlmostEqual(float(rows[1]["val_accuracy"]), 0.9, places=5)

    @unittest.skipUnless(HAS_MATPLOTLIB, "Matplotlib is not installed")
    def test_plot_training_history_exports_non_empty_png(self) -> None:
        history = [
            EpochMetrics(
                epoch=1,
                train_loss=0.7,
                train_accuracy=0.55,
                val_loss=0.6,
                val_accuracy=0.65,
            ),
            EpochMetrics(
                epoch=2,
                train_loss=0.45,
                train_accuracy=0.8,
                val_loss=0.4,
                val_accuracy=0.85,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            plot_path = plot_training_history(
                history, Path(tmp_dir) / "training_curves.png"
            )
            self.assertTrue(plot_path.is_file())
            self.assertGreater(plot_path.stat().st_size, 0)


class TextRegionCNNTrainerTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_trainer_runs_end_to_end_and_saves_hybrid_compatible_weights(self) -> None:
        from src.detection import HybridCNNTextDetector

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            train_samples = [
                _write_synthetic_sample(
                    tmp_root,
                    f"train_{idx}",
                    "TEXT",
                    BoundingBox(x_min=20, y_min=25, x_max=120, y_max=60),
                )
                for idx in range(4)
            ]
            val_samples = [
                _write_synthetic_sample(
                    tmp_root,
                    f"val_{idx}",
                    "WORD",
                    BoundingBox(x_min=30, y_min=30, x_max=130, y_max=65),
                )
                for idx in range(2)
            ]
            config = TrainingConfig(
                epochs=2,
                batch_size=4,
                learning_rate=0.001,
                patch_size=(32, 64),
                negatives_per_image=2,
                device="cpu",
                augment_train=False,
            )
            trainer = TextRegionCNNTrainer(config=config)
            output_dir = tmp_root / "outputs"

            with patch(
                "src.pipeline.train_text_cnn.plot_training_history"
            ) as mocked_plot:
                mocked_plot.side_effect = lambda history, out_path: out_path
                summary = trainer.train(
                    train_samples=train_samples,
                    val_samples=val_samples,
                    output_dir=output_dir,
                )

            self.assertEqual(len(summary.history), 2)
            self.assertTrue(summary.weights_path.is_file())
            self.assertTrue(summary.history_csv_path.is_file())
            detector = HybridCNNTextDetector(
                weights_path=summary.weights_path,
                confidence_threshold=0.1,
                patch_size=(32, 64),
                device="cpu",
            )
            sample_image = cv2.imread(str(val_samples[0].image_path))
            boxes = detector.detect(sample_image)
            self.assertIsInstance(boxes, list)
