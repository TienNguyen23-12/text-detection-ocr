import csv
import importlib.util
import io
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.core.interfaces import BaseTextDetector
from src.core.models import BoundingBox
from src.evaluation.dataset import DatasetSample, TextAnnotation
from src.pipeline.config_loader import deep_merge_dicts, load_merged_config
from src.pipeline.train_text_cnn import (
    EpochMetrics,
    ProposalLabelRule,
    ProposalPatches,
    ProposalPatchMiner,
    RandomDocumentDegrader,
    TextPatchDatasetBuilder,
    TextRegionCNNTrainer,
    TrainingConfig,
    compute_balanced_sampling_weights,
    compute_line_fits,
    compute_overlap_shares,
    load_dataset_splits_from_config,
    plot_training_history,
    save_history_csv,
)
from src.preprocessing.augmentation import DocumentAugmentor
from src.preprocessing.geometry import ResizeLongSidePreprocessor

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
        self.assertEqual(len(merged["datasets"]), 11)

        training_cfg = TrainingConfig.from_config_dict(merged)
        self.assertEqual(training_cfg.epochs, 5)
        self.assertEqual(training_cfg.batch_size, 128)
        self.assertEqual(training_cfg.negatives_per_image, 6)
        self.assertEqual(training_cfg.hard_negatives_per_image, 4)
        self.assertAlmostEqual(training_cfg.weight_decay, 0.0005)
        self.assertAlmostEqual(training_cfg.label_smoothing, 0.05)
        self.assertAlmostEqual(training_cfg.dropout, 0.3)
        self.assertEqual(training_cfg.early_stopping_patience, 5)
        self.assertEqual(training_cfg.lr_scheduler_patience, 2)
        self.assertEqual(training_cfg.checkpoint_metric, "val_loss")
        self.assertTrue(training_cfg.use_class_weights)
        self.assertTrue(training_cfg.adaptive_negatives)
        self.assertFalse(training_cfg.offline_augment_positives)
        self.assertEqual(training_cfg.max_patches_per_source, 150000)
        self.assertEqual(training_cfg.patch_shard_size, 2000)
        self.assertEqual(training_cfg.num_workers, 0)
        self.assertEqual(training_cfg.io_workers, 8)
        self.assertEqual(training_cfg.patch_size, (32, 64))
        self.assertEqual(training_cfg.seed, 42)
        self.assertEqual(merged["dataset"]["split_mode"], "two_stage")
        self.assertAlmostEqual(merged["dataset"]["train_pool_ratio"], 0.8)
        self.assertAlmostEqual(merged["dataset"]["train_from_pool_ratio"], 0.9)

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

    def test_load_dataset_splits_from_config_cleans_and_splits_two_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            icdar_img_dir = root / "icdar" / "images"
            icdar_gt_dir = root / "icdar" / "gt"
            icdar_img_dir.mkdir(parents=True)
            icdar_gt_dir.mkdir(parents=True)
            for idx in range(20):
                image = np.full((100, 180, 3), 240, dtype=np.uint8)
                cv2.imwrite(str(icdar_img_dir / f"img_{idx:02d}.png"), image)
                (icdar_gt_dir / f"gt_img_{idx:02d}.txt").write_text(
                    "10,10,80,10,80,40,10,40,HELLO\n", encoding="utf-8"
                )

            cv2.imwrite(
                str(icdar_img_dir / "img_empty.png"),
                np.full((100, 180, 3), 240, dtype=np.uint8),
            )
            (icdar_gt_dir / "gt_img_empty.txt").write_text(
                "10,10,10,10,10,10,10,10,DEGENERATE\n", encoding="utf-8"
            )

            sroie_img_dir = root / "sroie" / "img"
            sroie_box_dir = root / "sroie" / "box"
            sroie_img_dir.mkdir(parents=True)
            sroie_box_dir.mkdir(parents=True)
            for idx in range(10):
                image = np.full((100, 180, 3), 235, dtype=np.uint8)
                cv2.imwrite(str(sroie_img_dir / f"receipt_{idx:02d}.jpg"), image)
                (sroie_box_dir / f"receipt_{idx:02d}.txt").write_text(
                    "12,12,90,12,90,42,12,42,TOTAL\n", encoding="utf-8"
                )

            fb_img_dir = root / "feedback" / "images"
            fb_gt_dir = root / "feedback" / "gt"
            fb_img_dir.mkdir(parents=True)
            fb_gt_dir.mkdir(parents=True)
            for idx in range(2):
                image = np.full((100, 180, 3), 230, dtype=np.uint8)
                cv2.imwrite(str(fb_img_dir / f"fb_{idx}.png"), image)
                (fb_gt_dir / f"gt_fb_{idx}.txt").write_text(
                    "10,10,70,10,70,40,10,40,FB\n", encoding="utf-8"
                )

            cfg = {
                "datasets": [
                    {"name": "icdar2015", "root": str(root / "icdar")},
                    {"name": "sroie2019", "root": str(root / "sroie")},
                    {
                        "name": "feedback",
                        "root": str(root / "feedback"),
                        "train_only": True,
                    },
                ],
                "dataset": {
                    "split_mode": "two_stage",
                    "train_pool_ratio": 0.8,
                    "train_from_pool_ratio": 0.9,
                    "stratify_by_source": True,
                    "clean_enabled": True,
                    "clean_shard_size": 4,
                    "min_box_size": 2,
                    "drop_empty_annotations": True,
                    "seed": 42,
                },
            }
            train_samples, val_samples, test_samples = load_dataset_splits_from_config(
                cfg
            )

        self.assertEqual(len(train_samples), 23)
        self.assertEqual(len(val_samples), 3)
        self.assertEqual(len(test_samples), 6)
        self.assertTrue(
            all(
                item.image_path.name != "img_empty.png"
                for item in train_samples + val_samples + test_samples
            )
        )
        self.assertEqual(
            sum(1 for item in train_samples if item.source == "feedback"), 2
        )
        self.assertEqual(sum(1 for item in val_samples if item.source == "feedback"), 0)
        self.assertEqual(
            sum(1 for item in test_samples if item.source == "feedback"), 0
        )


class PatchExtractionAndArtifactTests(unittest.TestCase):
    def test_overlap_share_is_relative_to_the_smaller_box(self) -> None:
        candidate = BoundingBox(x_min=0, y_min=0, x_max=100, y_max=100)
        text_boxes = np.array(
            [[10, 10, 20, 20], [95, 0, 105, 10], [200, 200, 210, 210]]
        )

        shares = compute_overlap_shares(candidate, text_boxes)

        np.testing.assert_allclose(shares, [1.0, 0.5, 0.0])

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
                max_negative_overlap=0.1,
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

    def test_negative_patches_exclude_boxes_that_cover_small_words(self) -> None:
        page = np.full((400, 400), 255, dtype=np.uint8)
        words = [
            BoundingBox(x_min=x, y_min=y, x_max=x + 24, y_max=y + 10)
            for y in range(20, 380, 40)
            for x in range(20, 180, 40)
        ]
        for word in words:
            page[word.y_min : word.y_max, word.x_min : word.x_max] = 100
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "dense.png"
            cv2.imwrite(str(image_path), page)
            sample = DatasetSample(
                image_path=image_path,
                gt_path=None,
                split="train",
                width=400,
                height=400,
                extension=".png",
                annotations=[
                    TextAnnotation(box=word, transcription="word", legible=True)
                    for word in words
                ],
                source="funsd",
            )
            images, labels = TextPatchDatasetBuilder().extract_uint8_patches(
                samples=[sample],
                patch_size=(32, 64),
                negatives_per_image=20,
                hard_negatives_per_image=20,
            )

        negatives = images[labels == 0].reshape(int((labels == 0).sum()), -1)
        word_pixel_share = ((negatives > 50) & (negatives < 200)).mean(axis=1)
        self.assertGreaterEqual(len(negatives), 20)
        self.assertLess(float(word_pixel_share.max()), 0.05)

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
                    max_negative_overlap=0.1,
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

    def test_extract_uint8_patches_divide_and_conquer_shards_and_merges(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            samples: list[DatasetSample] = []
            for idx in range(6):
                sample = _write_synthetic_sample(
                    tmp_root,
                    f"icdar_{idx}",
                    "TEXT",
                    BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60),
                )
                samples.append(sample)
            for idx in range(4):
                sample = _write_synthetic_sample(
                    tmp_root,
                    f"sroie_{idx}",
                    "TOTAL",
                    BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60),
                )
                samples.append(
                    DatasetSample(
                        image_path=sample.image_path,
                        gt_path=sample.gt_path,
                        split="train",
                        width=sample.width,
                        height=sample.height,
                        extension=sample.extension,
                        annotations=sample.annotations,
                        source="sroie2019",
                    )
                )

            builder = TextPatchDatasetBuilder()
            captured = io.StringIO()
            with redirect_stdout(captured):
                images_a, labels_a = builder.extract_uint8_patches_divide_and_conquer(
                    samples=samples,
                    patch_size=(32, 64),
                    negatives_per_image=1,
                    max_patches_per_source=6,
                    shard_size=3,
                    seed=42,
                    progress_interval=0,
                    progress_label="train",
                )
            images_b, labels_b = builder.extract_uint8_patches_divide_and_conquer(
                samples=samples,
                patch_size=(32, 64),
                negatives_per_image=1,
                max_patches_per_source=6,
                shard_size=3,
                seed=42,
                progress_interval=0,
                progress_label=None,
            )

        output = captured.getvalue()
        self.assertIn("[train] Merged 4 shards -> 12 patches", output)
        self.assertEqual(images_a.dtype, np.uint8)
        self.assertEqual(images_a.shape, (12, 1, 32, 64))
        self.assertEqual(labels_a.shape, (12,))
        self.assertTrue(np.array_equal(images_a, images_b))
        self.assertTrue(np.array_equal(labels_a, labels_b))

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


class _FixedBoxDetector(BaseTextDetector):
    def __init__(self, boxes: list[BoundingBox]) -> None:
        self._boxes = boxes

    @property
    def name(self) -> str:
        return "fixed_boxes"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        return list(self._boxes)


class _RecordingMiner:
    def __init__(self) -> None:
        self.mined_sources: list[list[str]] = []
        self.degraded_copies: list[int] = []

    def mine_patches(
        self,
        samples: list[DatasetSample],
        label_rule: ProposalLabelRule,
        io_workers: int,
        degraded_copies: int = 0,
        seed: int = 0,
    ) -> ProposalPatches:
        self.mined_sources.append([sample.source for sample in samples])
        self.degraded_copies.append(degraded_copies)
        return ProposalPatches(
            images=np.zeros((3, 1, 32, 64), dtype=np.uint8),
            labels=np.array([0, 0, 1], dtype=np.int64),
            sources=np.array(["funsd"] * 3),
        )


class ProposalPatchMinerTests(unittest.TestCase):
    def test_line_fit_accepts_partial_lines_and_rejects_blocks_and_background(
        self,
    ) -> None:
        lines = np.array([[0, 0, 200, 20], [0, 22, 200, 42]])
        boxes = np.array(
            [[0, 0, 100, 20], [0, 0, 200, 42], [0, 100, 50, 120], [0, 0, 400, 20]]
        )

        fits = compute_line_fits(boxes, lines)

        np.testing.assert_allclose(fits, [1.0, 200 * 20 / (200 * 42), 0.0, 0.5])

    def test_line_fit_without_text_lines_is_zero(self) -> None:
        fits = compute_line_fits(np.array([[0, 0, 10, 10]]), np.empty((0, 4)))

        np.testing.assert_array_equal(fits, [0.0])

    def test_miner_labels_detector_proposals_against_text_lines(self) -> None:
        text_box = BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60)
        background_box = BoundingBox(x_min=150, y_min=80, x_max=220, y_max=110)
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample = _write_synthetic_sample(
                Path(tmp_dir), "doc_01", "HCMUTE", text_box
            )
            miner = ProposalPatchMiner(
                preprocessors=[],
                proposal_detector=_FixedBoxDetector([text_box, background_box]),
            )
            patches = miner.mine_patches(
                [replace(sample, source="funsd")], ProposalLabelRule(), io_workers=2
            )

        self.assertEqual(patches.labels.tolist(), [1, 0])
        self.assertEqual(patches.sources.tolist(), ["funsd", "funsd"])
        self.assertEqual(patches.images.shape, (2, 1, 32, 64))
        self.assertEqual(patches.images.dtype, np.uint8)

    def test_label_rule_leaves_out_ambiguous_and_untrusted_proposals(self) -> None:
        rule = ProposalLabelRule(
            min_line_fit=0.5,
            max_background_fit=0.3,
            text_only_sources=("sroie2019",),
        )

        self.assertEqual(rule.label_of(0.5, "funsd"), 1)
        self.assertIsNone(rule.label_of(0.4, "funsd"))
        self.assertEqual(rule.label_of(0.3, "funsd"), 0)
        self.assertEqual(rule.label_of(0.9, "sroie2019"), 1)
        self.assertIsNone(rule.label_of(0.0, "sroie2019"))

    def test_miner_skips_proposals_without_a_label(self) -> None:
        text_box = BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60)
        background_box = BoundingBox(x_min=150, y_min=80, x_max=220, y_max=110)
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample = _write_synthetic_sample(
                Path(tmp_dir), "doc_01", "HCMUTE", text_box
            )
            miner = ProposalPatchMiner(
                preprocessors=[],
                proposal_detector=_FixedBoxDetector([text_box, background_box]),
            )
            patches = miner.mine_patches(
                [replace(sample, source="sroie2019")],
                ProposalLabelRule(text_only_sources=("sroie2019",)),
                io_workers=1,
            )

        self.assertEqual(patches.labels.tolist(), [1])

    def test_miner_adds_degraded_copies_as_their_own_source(self) -> None:
        text_box = BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60)
        background_box = BoundingBox(x_min=150, y_min=80, x_max=220, y_max=110)
        with tempfile.TemporaryDirectory() as tmp_dir:
            form = replace(
                _write_synthetic_sample(Path(tmp_dir), "doc_01", "HCMUTE", text_box),
                source="funsd",
            )
            receipt = replace(form, source="sroie2019")
            miner = ProposalPatchMiner(
                preprocessors=[],
                proposal_detector=_FixedBoxDetector([text_box, background_box]),
            )
            patches, repeated_patches = (
                miner.mine_patches(
                    [form, receipt],
                    ProposalLabelRule(text_only_sources=("sroie2019",)),
                    io_workers=2,
                    degraded_copies=2,
                    seed=7,
                )
                for _ in range(2)
            )

        self.assertEqual(patches.labels.tolist(), [1, 0, 1] * 3)
        self.assertEqual(
            patches.sources.tolist(),
            ["funsd", "funsd", "sroie2019"]
            + ["funsd-degraded", "funsd-degraded", "sroie2019-degraded"] * 2,
        )
        self.assertFalse(np.array_equal(patches.images[0], patches.images[3]))
        np.testing.assert_array_equal(patches.images, repeated_patches.images)

    def test_degrader_draws_every_kind_and_keeps_the_image_geometry(self) -> None:
        image = np.full((60, 90, 3), 200, dtype=np.uint8)
        cv2.putText(image, "TEXT", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20,) * 3, 2)
        augmentor = Mock(wraps=DocumentAugmentor())
        degrader = RandomDocumentDegrader(augmentor)

        degraded_images = [
            degrader.degrade(image, random.Random(seed)) for seed in range(40)
        ]

        for degraded in degraded_images:
            self.assertEqual(degraded.shape, image.shape)
            self.assertEqual(degraded.dtype, np.uint8)
            self.assertFalse(np.array_equal(degraded, image))
        self.assertEqual(
            {call[0] for call in augmentor.method_calls},
            {
                "add_salt_pepper_noise",
                "add_gaussian_noise",
                "add_motion_blur",
                "adjust_brightness_contrast",
                "add_uneven_illumination",
            },
        )

    def test_sampling_weights_balance_classes_then_sources(self) -> None:
        labels = np.array([1, 1, 1, 1, 0, 0, 0])
        sources = np.array(
            ["funsd", "sroie2019", "sroie2019", "sroie2019"] + ["funsd"] * 3
        )

        weights = compute_balanced_sampling_weights(labels, sources)

        np.testing.assert_allclose(weights, [1 / 2] + [1 / 6] * 3 + [1 / 3] * 3)

    def test_miner_compares_proposals_in_the_source_frame(self) -> None:
        text_box = BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60)
        enlarged_box = BoundingBox(x_min=40, y_min=50, x_max=260, y_max=120)
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample = _write_synthetic_sample(
                Path(tmp_dir), "doc_01", "HCMUTE", text_box
            )
            miner = ProposalPatchMiner(
                preprocessors=[ResizeLongSidePreprocessor(480, min_long_side=480)],
                proposal_detector=_FixedBoxDetector([enlarged_box]),
            )
            mined = miner.mine_sample(sample)

        self.assertEqual(len(mined.boxes), 1)
        self.assertAlmostEqual(float(mined.line_fits[0]), 1.0, places=6)

    def test_miner_skips_unreadable_images(self) -> None:
        box = BoundingBox(x_min=20, y_min=25, x_max=130, y_max=60)
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample = _write_synthetic_sample(Path(tmp_dir), "doc_01", "TEXT", box)
            sample.image_path.unlink()
            miner = ProposalPatchMiner(
                preprocessors=[], proposal_detector=_FixedBoxDetector([box])
            )
            patches = miner.mine_patches([sample], ProposalLabelRule(), io_workers=1)

        self.assertEqual(patches.images.shape, (0, 1, 32, 64))
        self.assertEqual(patches.labels.shape, (0,))

    def test_training_config_reads_and_validates_proposal_settings(self) -> None:
        config = TrainingConfig.from_config_dict(
            {
                "training": {
                    "proposal_sources": ["funsd", "sroie2019"],
                    "proposal_min_line_fit": 0.6,
                    "proposal_max_background_fit": 0.2,
                    "proposal_text_only_sources": ["sroie2019"],
                    "proposal_degraded_copies": 2,
                    "document_epochs": 3,
                    "document_learning_rate": 0.0002,
                }
            }
        )

        self.assertEqual(config.proposal_sources, ("funsd", "sroie2019"))
        self.assertEqual(
            config.proposal_label_rule,
            ProposalLabelRule(
                min_line_fit=0.6,
                max_background_fit=0.2,
                text_only_sources=("sroie2019",),
            ),
        )
        self.assertEqual(config.proposal_degraded_copies, 2)
        self.assertEqual(config.document_epochs, 3)
        self.assertEqual(config.document_learning_rate, 0.0002)
        with self.assertRaises(ValueError):
            TrainingConfig(proposal_min_line_fit=0.0)
        with self.assertRaises(ValueError):
            TrainingConfig(proposal_min_line_fit=0.5, proposal_max_background_fit=0.5)
        with self.assertRaises(ValueError):
            TrainingConfig(proposal_degraded_copies=-1)
        with self.assertRaises(ValueError):
            TrainingConfig(document_epochs=-1)
        with self.assertRaises(ValueError):
            TrainingConfig(document_learning_rate=0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_trainer_mines_only_the_configured_sources(self) -> None:
        box = BoundingBox(x_min=20, y_min=25, x_max=120, y_max=60)
        miner = _RecordingMiner()
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            scene = _write_synthetic_sample(root, "scene", "TEXT", box)
            form = replace(
                _write_synthetic_sample(root, "form", "TEXT", box), source="funsd"
            )
            trainer = TextRegionCNNTrainer(
                config=TrainingConfig(
                    epochs=1,
                    batch_size=2,
                    negatives_per_image=0,
                    hard_negatives_per_image=0,
                    device="cpu",
                    proposal_sources=("funsd",),
                    proposal_degraded_copies=2,
                ),
                proposal_miner=miner,
            )
            with (
                patch("src.pipeline.train_text_cnn.plot_training_history"),
                redirect_stdout(output),
            ):
                trainer.train([scene, form], [form], root / "outputs")

        self.assertEqual(miner.mined_sources, [["funsd"], ["funsd"]])
        self.assertEqual(miner.degraded_copies, [2, 0])
        self.assertIn("[train-proposals] 3 patches (pos=1, neg=2)", output.getvalue())

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_trainer_finishes_on_document_proposals_and_saves_the_last_epoch(
        self,
    ) -> None:
        import torch

        box = BoundingBox(x_min=20, y_min=25, x_max=120, y_max=60)
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            form = replace(
                _write_synthetic_sample(root, "form", "TEXT", box), source="funsd"
            )
            trainer = TextRegionCNNTrainer(
                config=TrainingConfig(
                    epochs=1,
                    batch_size=2,
                    negatives_per_image=0,
                    hard_negatives_per_image=0,
                    device="cpu",
                    proposal_sources=("funsd",),
                    document_epochs=2,
                    document_learning_rate=0.0002,
                ),
                proposal_miner=_RecordingMiner(),
            )
            with (
                patch("src.pipeline.train_text_cnn.plot_training_history"),
                redirect_stdout(io.StringIO()),
            ):
                summary = trainer.train([form], [form], root / "outputs")
            checkpoint = torch.load(summary.weights_path, weights_only=True)

        self.assertEqual([item.epoch for item in summary.history], [1, 2, 3])
        self.assertAlmostEqual(summary.history[1].learning_rate, 0.0002)
        self.assertLess(
            summary.history[2].learning_rate, summary.history[1].learning_rate
        )
        self.assertEqual(checkpoint["epoch"], 3)
        self.assertEqual(summary.best_epoch, 3)
        self.assertEqual(summary.best_val_loss, summary.history[-1].val_loss)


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

    def test_training_config_validates_weight_decay_and_early_stopping(self) -> None:
        parsed = TrainingConfig.from_config_dict(
            {
                "training": {
                    "epochs": 10,
                    "weight_decay": 0.0005,
                    "label_smoothing": 0.1,
                    "dropout": 0.25,
                    "early_stopping_patience": 3,
                    "lr_scheduler_patience": 2,
                    "checkpoint_metric": "val_loss",
                }
            }
        )
        self.assertAlmostEqual(parsed.weight_decay, 0.0005)
        self.assertAlmostEqual(parsed.label_smoothing, 0.1)
        self.assertAlmostEqual(parsed.dropout, 0.25)
        self.assertEqual(parsed.early_stopping_patience, 3)
        self.assertEqual(parsed.lr_scheduler_patience, 2)
        self.assertEqual(parsed.checkpoint_metric, "val_loss")
        with self.assertRaises(ValueError):
            TrainingConfig(weight_decay=-0.1)
        with self.assertRaises(ValueError):
            TrainingConfig(early_stopping_patience=-1)
        with self.assertRaises(ValueError):
            TrainingConfig(label_smoothing=1.0)
        with self.assertRaises(ValueError):
            TrainingConfig(dropout=1.0)
        with self.assertRaises(ValueError):
            TrainingConfig(checkpoint_metric="unknown")

    def test_extract_uint8_patches_skips_negatives_on_word_crop_and_scales_adaptive(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            crop_img_path = tmp_root / "word_01.png"
            cv2.imwrite(
                str(crop_img_path),
                np.full((40, 120, 3), 240, dtype=np.uint8),
            )
            word_crop_sample = DatasetSample(
                image_path=crop_img_path,
                gt_path=None,
                split="train",
                width=120,
                height=40,
                extension=".png",
                annotations=[
                    TextAnnotation(
                        box=BoundingBox(x_min=0, y_min=0, x_max=120, y_max=40),
                        transcription="WORD",
                        legible=True,
                    )
                ],
                source="synthtext",
            )
            scene_img_path = tmp_root / "scene_01.png"
            cv2.imwrite(
                str(scene_img_path),
                np.full((240, 320, 3), 240, dtype=np.uint8),
            )
            dense_boxes = [
                TextAnnotation(
                    box=BoundingBox(
                        x_min=10 + idx * 45,
                        y_min=15,
                        x_max=45 + idx * 45,
                        y_max=40,
                    ),
                    transcription=f"W{idx}",
                    legible=True,
                )
                for idx in range(5)
            ]
            scene_sample = DatasetSample(
                image_path=scene_img_path,
                gt_path=None,
                split="train",
                width=320,
                height=240,
                extension=".png",
                annotations=dense_boxes,
                source="icdar2015",
            )

            builder = TextPatchDatasetBuilder()
            _, crop_labels = builder.extract_uint8_patches(
                samples=[word_crop_sample],
                patch_size=(32, 64),
                negatives_per_image=4,
                hard_negatives_per_image=2,
                seed=7,
            )
            _, scene_labels = builder.extract_uint8_patches(
                samples=[scene_sample],
                patch_size=(32, 64),
                negatives_per_image=2,
                hard_negatives_per_image=1,
                adaptive_negatives=True,
                seed=7,
            )

        self.assertEqual(int((crop_labels == 1).sum()), 1)
        self.assertEqual(int((crop_labels == 0).sum()), 0)
        self.assertEqual(int((scene_labels == 1).sum()), 5)
        self.assertGreater(int((scene_labels == 0).sum()), 3)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_trainer_val_loss_checkpoint_and_test_split_evaluation(self) -> None:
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
            test_samples = [
                _write_synthetic_sample(
                    tmp_root,
                    f"test_{idx}",
                    "OCR",
                    BoundingBox(x_min=25, y_min=25, x_max=125, y_max=60),
                )
                for idx in range(2)
            ]
            config = TrainingConfig(
                epochs=2,
                batch_size=4,
                learning_rate=0.001,
                weight_decay=0.0005,
                label_smoothing=0.05,
                dropout=0.3,
                early_stopping_patience=2,
                lr_scheduler_patience=1,
                checkpoint_metric="val_loss",
                use_class_weights=True,
                adaptive_negatives=True,
                patch_size=(32, 64),
                negatives_per_image=2,
                hard_negatives_per_image=1,
                device="cpu",
                augment_train=True,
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

            with summary.history_csv_path.open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 2)
            self.assertIn("val_f1", rows[0])
            self.assertIn("learning_rate", rows[0])
            self.assertGreater(summary.best_val_loss, 0.0)

            test_metrics = trainer.evaluate_patches(
                samples=test_samples,
                weights_path=summary.weights_path,
            )
            self.assertGreater(test_metrics.total_patches, 0)
            self.assertGreaterEqual(test_metrics.accuracy, 0.0)
            self.assertLessEqual(test_metrics.accuracy, 1.0)
            self.assertGreaterEqual(test_metrics.f1_score, 0.0)
