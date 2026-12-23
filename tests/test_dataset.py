import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.core.models import BoundingBox
from src.evaluation.dataset import (
    DataCleanConfig,
    DatasetSample,
    ICDAR2015DatasetLoader,
    TextAnnotation,
)
from src.preprocessing.augmentation import DocumentAugmentor


class ICDAR2015DatasetLoaderTests(unittest.TestCase):
    def _create_sample_dataset(
        self, root: Path, use_kaggle_layout: bool = False
    ) -> tuple[Path, Path]:
        if use_kaggle_layout:
            images_dir = root / "ch4_training_images"
            gt_dir = root / "ch4_training_localization_transcription_gt"
        else:
            images_dir = root / "images"
            gt_dir = root / "gt"

        images_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(1, 11):
            width = 100 + idx * 10
            height = 60 + idx * 5
            img = np.full((height, width, 3), 180, dtype=np.uint8)
            ext = ".jpg" if idx % 2 == 0 else ".png"
            img_path = images_dir / f"img_{idx}{ext}"
            cv2.imwrite(str(img_path), img)

            gt_lines = [
                "\ufeff10,10,50,10,50,30,10,30,HELLO,WORLD",
                "60,15,90,15,90,35,60,35,###",
                "20,20,20,20,20,20,20,20,DEGENERATE",
            ]
            gt_path = gt_dir / f"gt_img_{idx}.txt"
            gt_path.write_text("\n".join(gt_lines), encoding="utf-8")

        return images_dir, gt_dir

    def test_load_from_explicit_dirs_parses_bom_commas_and_skips_degenerate(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir, gt_dir = self._create_sample_dataset(
                root, use_kaggle_layout=False
            )

            loader = ICDAR2015DatasetLoader()
            samples = loader.load(images_dir=images_dir, gt_dir=gt_dir)

            self.assertEqual(len(samples), 10)
            first = samples[0]
            self.assertEqual(len(first.annotations), 2)
            self.assertEqual(first.annotations[0].transcription, "HELLO,WORLD")
            self.assertTrue(first.annotations[0].legible)
            self.assertEqual(first.annotations[1].transcription, "###")
            self.assertFalse(first.annotations[1].legible)

    def test_load_auto_detects_kaggle_layout_and_splits_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._create_sample_dataset(root, use_kaggle_layout=True)

            loader = ICDAR2015DatasetLoader()
            samples = loader.load_from_root(root)
            split_a = loader.split_samples(
                samples, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42
            )
            split_b = loader.split_samples(
                samples, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42
            )

            self.assertEqual([s.split for s in split_a], [s.split for s in split_b])
            names_by_split = {
                split: {s.image_path.name for s in split_a if s.split == split}
                for split in ("train", "val", "test")
            }
            self.assertEqual(len(names_by_split["train"]), 7)
            self.assertEqual(len(names_by_split["val"]), 2)
            self.assertEqual(len(names_by_split["test"]), 1)
            self.assertTrue(names_by_split["train"].isdisjoint(names_by_split["val"]))
            self.assertTrue(names_by_split["train"].isdisjoint(names_by_split["test"]))
            self.assertTrue(names_by_split["val"].isdisjoint(names_by_split["test"]))

            summary = loader.summarize(split_a)
            self.assertEqual(summary.total_images, 10)
            self.assertEqual(summary.format_counts, {".jpg": 5, ".png": 5})
            self.assertEqual(summary.total_annotations, 20)
            self.assertEqual(summary.legible_annotations, 10)
            self.assertEqual(summary.illegible_annotations, 10)

            out_dir = root / "outputs"
            summary_path, splits_path = loader.export_summary(split_a, out_dir)
            self.assertTrue(summary_path.exists())
            self.assertTrue(splits_path.exists())
            parsed = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["total_images"], 10)

    def test_split_rejects_invalid_ratios(self) -> None:
        loader = ICDAR2015DatasetLoader()
        with self.assertRaises(ValueError):
            loader.split_samples([], train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)

    def test_load_multiple_supports_icdar_sroie_and_funsd_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            icdar_root = root / "icdar"
            self._create_sample_dataset(icdar_root, use_kaggle_layout=True)

            sroie_img_dir = root / "sroie" / "train" / "img"
            sroie_box_dir = root / "sroie" / "train" / "box"
            sroie_img_dir.mkdir(parents=True)
            sroie_box_dir.mkdir(parents=True)
            cv2.imwrite(
                str(sroie_img_dir / "receipt_1.jpg"),
                np.full((80, 120, 3), 240, dtype=np.uint8),
            )
            (sroie_box_dir / "receipt_1.txt").write_text(
                "5,10,60,10,60,25,5,25,TOTAL 50.00\n",
                encoding="utf-8",
            )

            funsd_img_dir = root / "funsd" / "training_data" / "images"
            funsd_ann_dir = root / "funsd" / "training_data" / "annotations"
            funsd_img_dir.mkdir(parents=True)
            funsd_ann_dir.mkdir(parents=True)
            cv2.imwrite(
                str(funsd_img_dir / "form_1.png"),
                np.full((100, 140, 3), 255, dtype=np.uint8),
            )
            funsd_payload = {
                "form": [
                    {
                        "box": [10, 10, 90, 30],
                        "text": "DATE 2026",
                        "words": [
                            {"box": [10, 10, 45, 30], "text": "DATE"},
                            {"box": [50, 10, 90, 30], "text": "2026"},
                            {"box": [20, 20, 20, 20], "text": "BAD"},
                        ],
                    },
                    {"box": [10, 40, 80, 60], "text": "", "words": []},
                ]
            }
            (funsd_ann_dir / "form_1.json").write_text(
                json.dumps(funsd_payload), encoding="utf-8"
            )

            loader = ICDAR2015DatasetLoader()
            combined = loader.load_multiple(
                [
                    ("icdar2015", icdar_root),
                    ("sroie2019", root / "sroie"),
                    ("funsd", root / "funsd"),
                ]
            )
            summary = loader.summarize(combined)

            self.assertEqual(summary.total_images, 12)
            self.assertEqual(
                summary.source_counts, {"icdar2015": 10, "sroie2019": 1, "funsd": 1}
            )
            sroie_sample = next(
                sample for sample in combined if sample.source == "sroie2019"
            )
            funsd_sample = next(
                sample for sample in combined if sample.source == "funsd"
            )
            self.assertEqual(sroie_sample.annotations[0].transcription, "TOTAL 50.00")
            self.assertEqual(
                [ann.transcription for ann in funsd_sample.annotations],
                ["DATE", "2026", ""],
            )
            self.assertFalse(funsd_sample.annotations[2].legible)

    def test_load_from_root_supports_cord_train_layout_with_quad_words(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "train" / "image"
            json_dir = root / "train" / "json"
            image_dir.mkdir(parents=True)
            json_dir.mkdir(parents=True)
            cv2.imwrite(
                str(image_dir / "receipt_00000.png"),
                np.full((120, 200, 3), 250, dtype=np.uint8),
            )
            payload = {
                "valid_line": [
                    {
                        "words": [
                            {
                                "quad": {
                                    "x1": 10,
                                    "y1": 10,
                                    "x2": 60,
                                    "y2": 10,
                                    "x3": 60,
                                    "y3": 24,
                                    "x4": 10,
                                    "y4": 24,
                                },
                                "text": "TOTAL",
                            },
                            {
                                "quad": {
                                    "x1": 70,
                                    "y1": 10,
                                    "x2": 70,
                                    "y2": 10,
                                    "x3": 70,
                                    "y3": 10,
                                    "x4": 70,
                                    "y4": 10,
                                },
                                "text": "DEGENERATE",
                            },
                        ]
                    },
                    {
                        "words": [
                            {
                                "quad": {
                                    "x1": 10,
                                    "y1": 40,
                                    "x2": 90,
                                    "y2": 40,
                                    "x3": 90,
                                    "y3": 56,
                                    "x4": 10,
                                    "y4": 56,
                                },
                                "text": "50,000",
                            }
                        ]
                    },
                ]
            }
            (json_dir / "receipt_00000.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

            samples = ICDAR2015DatasetLoader().load_from_root(
                root, source="cord", dataset_format="cord"
            )

            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].source, "cord")
            self.assertEqual(
                [ann.transcription for ann in samples[0].annotations],
                ["TOTAL", "50,000"],
            )

    def test_load_from_root_supports_textocr_json_manifest_and_max_samples(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "train_val_images" / "train_images"
            img_dir.mkdir(parents=True)
            for idx in range(3):
                cv2.imwrite(
                    str(img_dir / f"sample_{idx}.jpg"),
                    np.full((90, 160, 3), 230, dtype=np.uint8),
                )

            manifest = {
                "imgs": {
                    f"id_{idx}": {
                        "file_name": f"train/sample_{idx}.jpg",
                        "width": 160,
                        "height": 90,
                    }
                    for idx in range(3)
                },
                "anns": {
                    "a1": {
                        "image_id": "id_0",
                        "bbox": [10.0, 20.0, 50.0, 25.0],
                        "utf8_string": "HELLO",
                    },
                    "a2": {
                        "image_id": "id_0",
                        "bbox": [70.0, 20.0, 40.0, 20.0],
                        "utf8_string": ".",
                        "legibility": "illegible",
                    },
                    "a3": {
                        "image_id": "id_1",
                        "bbox": [5.0, 5.0, 0.0, 15.0],
                        "utf8_string": "BAD",
                    },
                },
            }
            (root / "TextOCR_0.1_train.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            loader = ICDAR2015DatasetLoader()
            all_samples = loader.load_from_root(root)
            self.assertEqual(len(all_samples), 3)
            self.assertEqual(all_samples[0].source, "textocr")
            self.assertEqual(len(all_samples[0].annotations), 2)
            self.assertEqual(all_samples[0].annotations[0].transcription, "HELLO")
            self.assertTrue(all_samples[0].annotations[0].legible)
            self.assertFalse(all_samples[0].annotations[1].legible)
            self.assertEqual(len(all_samples[1].annotations), 0)

            capped = loader.load_from_root(root, max_samples=2, seed=7)
            self.assertEqual(len(capped), 2)

    def test_load_from_root_supports_yolo_cocotext_ctw1500_and_word_crops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            coco_dir = root / "cocotext" / "data"
            coco_dir.mkdir(parents=True)
            cv2.imwrite(
                str(coco_dir / "0.jpg"),
                np.full((100, 200, 3), 240, dtype=np.uint8),
            )
            (coco_dir / "0.txt").write_text(
                "0 0.5 0.5 0.4 0.2\n",
                encoding="utf-8",
            )

            ctw_img_dir = root / "ctw" / "ctw1500_test_images"
            ctw_lbl_dir = root / "ctw" / "ctw1500_test_labels"
            ctw_img_dir.mkdir(parents=True)
            ctw_lbl_dir.mkdir(parents=True)
            cv2.imwrite(
                str(ctw_img_dir / "0001.jpg"),
                np.full((120, 180, 3), 240, dtype=np.uint8),
            )
            ctw_poly = ",".join(
                str(val)
                for val in (
                    10,
                    20,
                    30,
                    20,
                    50,
                    20,
                    70,
                    20,
                    70,
                    50,
                    50,
                    50,
                    30,
                    50,
                    10,
                    50,
                )
            )
            (ctw_lbl_dir / "0001.txt").write_text(
                f"{ctw_poly},####CURVED\n10,60,80,60,80,85,10,85,100,000\n",
                encoding="utf-8",
            )

            crop_dir = root / "crops" / "nested"
            crop_dir.mkdir(parents=True)
            for idx in range(4):
                cv2.imwrite(
                    str(crop_dir / f"word_{idx}.png"),
                    np.full((32, 64, 3), 220, dtype=np.uint8),
                )

            loader = ICDAR2015DatasetLoader()
            coco_samples = loader.load_from_root(root / "cocotext")
            self.assertEqual(len(coco_samples), 1)
            self.assertEqual(coco_samples[0].source, "cocotext")
            coco_box = coco_samples[0].annotations[0].box
            self.assertEqual((coco_box.x_min, coco_box.y_min), (60, 40))
            self.assertEqual((coco_box.x_max, coco_box.y_max), (140, 60))

            ctw_samples = loader.load_from_root(root / "ctw")
            self.assertEqual(len(ctw_samples), 1)
            self.assertEqual(len(ctw_samples[0].annotations), 2)
            self.assertEqual(ctw_samples[0].annotations[0].transcription, "CURVED")
            self.assertEqual(ctw_samples[0].annotations[1].transcription, "100,000")

            crop_samples = loader.load_from_root(
                root / "crops",
                source="synthtext",
                dataset_format="word_crop",
                max_samples=2,
                seed=42,
            )
            self.assertEqual(len(crop_samples), 2)
            self.assertEqual(crop_samples[0].source, "synthtext")
            self.assertEqual(crop_samples[0].annotations[0].box.width, 64)
            self.assertEqual(crop_samples[0].annotations[0].box.height, 32)
            self.assertEqual(crop_samples[0].annotations[0].transcription, "")
            self.assertTrue(crop_samples[0].annotations[0].legible)

    def test_collect_image_files_fast_respects_early_stop_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("a", "b"):
                sub_dir = root / sub
                sub_dir.mkdir(parents=True)
                for idx in range(5):
                    (sub_dir / f"img_{idx}.jpg").write_bytes(b"fake")
                (sub_dir / "note.txt").write_text("ignore", encoding="utf-8")

            loader = ICDAR2015DatasetLoader()
            limited = loader._collect_image_files_fast(root, limit=3)
            all_files = loader._collect_image_files_fast(root, limit=None)

            self.assertEqual(len(limited), 3)
            self.assertEqual(len(all_files), 10)
            self.assertEqual(limited, all_files[:3])

    def test_read_image_sizes_parallel_handles_many_images_and_corrupt_files(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths: list[Path] = []
            for idx in range(36):
                img_path = root / f"tile_{idx}.png"
                cv2.imwrite(
                    str(img_path),
                    np.full((24 + (idx % 3), 40, 3), 210, dtype=np.uint8),
                )
                paths.append(img_path)
            corrupt = root / "broken.png"
            corrupt.write_bytes(b"not-an-image")
            paths.append(corrupt)

            loader = ICDAR2015DatasetLoader()
            sizes = loader._read_image_sizes(paths, io_workers=4)

        self.assertEqual(len(sizes), 36)
        self.assertNotIn(corrupt, sizes)
        self.assertEqual(sizes[paths[0]], (40, 24))
        self.assertEqual(sizes[paths[1]], (40, 25))

    def test_clean_samples_divide_and_conquer_clips_filters_and_merges(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_img_a = root / "valid_a.png"
            valid_img_b = root / "valid_b.png"
            empty_img = root / "empty.png"
            for path in (valid_img_a, valid_img_b, empty_img):
                cv2.imwrite(str(path), np.full((60, 120, 3), 210, dtype=np.uint8))

            missing_img = root / "missing.png"
            sample_a_dup_small = DatasetSample(
                image_path=valid_img_a,
                gt_path=None,
                split="unassigned",
                width=120,
                height=60,
                extension=".png",
                annotations=[
                    TextAnnotation(
                        box=BoundingBox(x_min=-5, y_min=-3, x_max=150, y_max=70),
                        transcription=" CLIPPED ",
                        legible=True,
                    ),
                    TextAnnotation(
                        box=BoundingBox(x_min=10, y_min=10, x_max=11, y_max=11),
                        transcription="TINY",
                        legible=True,
                    ),
                ],
                source="icdar2015",
            )
            sample_a_dup_rich = DatasetSample(
                image_path=valid_img_a,
                gt_path=None,
                split="unassigned",
                width=120,
                height=60,
                extension=".png",
                annotations=[
                    TextAnnotation(
                        box=BoundingBox(x_min=-5, y_min=-3, x_max=150, y_max=70),
                        transcription="CLIPPED",
                        legible=True,
                    ),
                    TextAnnotation(
                        box=BoundingBox(x_min=20, y_min=20, x_max=60, y_max=40),
                        transcription="SECOND",
                        legible=True,
                    ),
                ],
                source="icdar2015",
            )
            sample_b = DatasetSample(
                image_path=valid_img_b,
                gt_path=None,
                split="unassigned",
                width=120,
                height=60,
                extension=".png",
                annotations=[
                    TextAnnotation(
                        box=BoundingBox(x_min=10, y_min=10, x_max=50, y_max=30),
                        transcription="OK",
                        legible=True,
                    )
                ],
                source="sroie2019",
            )
            sample_empty = DatasetSample(
                image_path=empty_img,
                gt_path=None,
                split="unassigned",
                width=120,
                height=60,
                extension=".png",
                annotations=[
                    TextAnnotation(
                        box=BoundingBox(x_min=5, y_min=5, x_max=6, y_max=6),
                        transcription="TOO_SMALL",
                        legible=True,
                    )
                ],
                source="icdar2015",
            )
            sample_missing = DatasetSample(
                image_path=missing_img,
                gt_path=None,
                split="unassigned",
                width=120,
                height=60,
                extension=".png",
                annotations=[
                    TextAnnotation(
                        box=BoundingBox(x_min=10, y_min=10, x_max=50, y_max=30),
                        transcription="GHOST",
                        legible=True,
                    )
                ],
                source="icdar2015",
            )

            raw_samples = [
                sample_a_dup_small,
                sample_empty,
                sample_b,
                sample_missing,
                sample_a_dup_rich,
            ]
            loader = ICDAR2015DatasetLoader()
            sharded_clean = loader.clean_samples(
                raw_samples,
                config=DataCleanConfig(
                    shard_size=2,
                    min_box_size=2,
                    drop_empty_annotations=True,
                    deduplicate=True,
                    io_workers=2,
                ),
            )
            single_clean = loader.clean_samples(
                raw_samples,
                config=DataCleanConfig(
                    shard_size=100,
                    min_box_size=2,
                    drop_empty_annotations=True,
                    deduplicate=True,
                    io_workers=1,
                ),
            )

        self.assertEqual(sharded_clean, single_clean)
        self.assertEqual(len(sharded_clean), 2)
        first = sharded_clean[0]
        self.assertEqual(first.source, "icdar2015")
        self.assertEqual(len(first.annotations), 2)
        clipped_box = first.annotations[0].box
        self.assertEqual((clipped_box.x_min, clipped_box.y_min), (0, 0))
        self.assertEqual((clipped_box.x_max, clipped_box.y_max), (120, 60))
        self.assertEqual(sharded_clean[1].source, "sroie2019")

    def test_split_two_stage_80_20_then_90_10_stratifies_and_is_disjoint(self) -> None:
        samples: list[DatasetSample] = []
        for idx in range(100):
            samples.append(
                DatasetSample(
                    image_path=Path(f"icdar_{idx:03d}.png"),
                    gt_path=None,
                    split="unassigned",
                    width=100,
                    height=50,
                    extension=".png",
                    annotations=[],
                    source="icdar2015",
                )
            )
        for idx in range(50):
            samples.append(
                DatasetSample(
                    image_path=Path(f"sroie_{idx:03d}.png"),
                    gt_path=None,
                    split="unassigned",
                    width=100,
                    height=50,
                    extension=".png",
                    annotations=[],
                    source="sroie2019",
                )
            )

        loader = ICDAR2015DatasetLoader()
        split_a = loader.split_two_stage(
            samples,
            train_pool_ratio=0.8,
            train_from_pool_ratio=0.9,
            seed=42,
            stratify_by_source=True,
        )
        split_b = loader.split_two_stage(
            samples,
            train_pool_ratio=0.8,
            train_from_pool_ratio=0.9,
            seed=42,
            stratify_by_source=True,
        )
        self.assertEqual(split_a, split_b)

        train_set = {s.image_path.name for s in split_a if s.split == "train"}
        val_set = {s.image_path.name for s in split_a if s.split == "val"}
        test_set = {s.image_path.name for s in split_a if s.split == "test"}

        self.assertEqual(len(train_set), 108)
        self.assertEqual(len(val_set), 12)
        self.assertEqual(len(test_set), 30)
        self.assertTrue(train_set.isdisjoint(val_set))
        self.assertTrue(train_set.isdisjoint(test_set))
        self.assertTrue(val_set.isdisjoint(test_set))

        icdar_counts = {
            split_name: sum(
                1 for s in split_a if s.source == "icdar2015" and s.split == split_name
            )
            for split_name in ("train", "val", "test")
        }
        sroie_counts = {
            split_name: sum(
                1 for s in split_a if s.source == "sroie2019" and s.split == split_name
            )
            for split_name in ("train", "val", "test")
        }
        self.assertEqual(icdar_counts, {"train": 72, "val": 8, "test": 20})
        self.assertEqual(sroie_counts, {"train": 36, "val": 4, "test": 10})

        with self.assertRaises(ValueError):
            loader.split_two_stage(samples, train_pool_ratio=1.2)
        with self.assertRaises(ValueError):
            loader.split_two_stage(samples, train_from_pool_ratio=-0.1)


class DocumentAugmentorTests(unittest.TestCase):
    def test_resize_with_pad_and_normalize(self) -> None:
        image = np.full((60, 120, 3), 200, dtype=np.uint8)
        augmentor = DocumentAugmentor()

        resized, scale, pad = augmentor.resize_with_pad(
            image, target_width=64, target_height=64
        )
        self.assertEqual(resized.shape, (64, 64, 3))
        self.assertEqual(resized.dtype, np.uint8)
        self.assertAlmostEqual(scale, 64.0 / 120.0, places=4)
        self.assertEqual(pad, (0, 16))

        normalized = augmentor.normalize_zero_one(resized)
        self.assertEqual(normalized.dtype, np.float32)
        self.assertGreaterEqual(float(normalized.min()), 0.0)
        self.assertLessEqual(float(normalized.max()), 1.0)

    def test_photometric_and_degradation_augmentations_preserve_shape_and_dtype(
        self,
    ) -> None:
        image = np.full((48, 64, 3), 120, dtype=np.uint8)
        image[16:32, 16:48] = 30
        augmentor = DocumentAugmentor()

        bright = augmentor.adjust_brightness_contrast(image, alpha=1.2, beta=15.0)
        rotated = augmentor.rotate(image, angle_deg=5.0)
        noisy = augmentor.add_salt_pepper_noise(image, amount=0.05, seed=7)
        gaussian_noisy = augmentor.add_gaussian_noise(
            image, mean=0.0, sigma=12.0, seed=7
        )
        blurred = augmentor.add_motion_blur(image, kernel_size=5, angle_deg=0.0)

        for out in (bright, rotated, noisy, gaussian_noisy, blurred):
            self.assertEqual(out.shape, image.shape)
            self.assertEqual(out.dtype, np.uint8)

        self.assertGreater(float(bright.mean()), float(image.mean()))
        self.assertTrue(np.any(noisy != image))
        self.assertTrue(np.any(gaussian_noisy != image))


if __name__ == "__main__":
    unittest.main()
