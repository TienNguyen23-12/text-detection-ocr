import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.core.models import (
    BoundingBox,
    PipelineResult,
    PipelineStageArtifact,
    RecognizedText,
)
from src.evaluation.dataset import ICDAR2015DatasetLoader
from src.pipeline.feedback_sync import (
    CommandResult,
    FeedbackDatasetStore,
    FeedbackRetrainWorkflow,
    KaggleSyncClient,
    KaggleSyncConfig,
    SubprocessCommandRunner,
    main,
)
from src.pipeline.train_text_cnn import load_dataset_splits_from_config

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeCommandRunner:
    def __init__(self, responses: list[CommandResult]) -> None:
        self._responses = list(responses)
        self.commands: list[list[str]] = []

    def run(self, command: list[str], cwd: Path | None = None) -> CommandResult:
        self.commands.append(list(command))
        if not self._responses:
            return CommandResult(returncode=0, stdout="ok", stderr="")
        return self._responses.pop(0)


class _PullWeightsCommandRunner:
    def __init__(self, weights_subpath: str = "outputs/best_text_cnn.pth") -> None:
        self._weights_subpath = weights_subpath
        self.commands: list[list[str]] = []

    def run(self, command: list[str], cwd: Path | None = None) -> CommandResult:
        self.commands.append(list(command))
        output_index = command.index("-p") + 1
        target_dir = Path(command[output_index])
        artifact = target_dir / self._weights_subpath
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"mock-weights")
        return CommandResult(returncode=0, stdout="downloaded", stderr="")


class _StubReloadableDetector:
    def __init__(self) -> None:
        self.reloaded_paths: list[Path] = []

    def reload_weights(self, weights_path: str | Path) -> None:
        self.reloaded_paths.append(Path(weights_path))


def _make_sample_pipeline_result(
    detections: list[RecognizedText] | None = None,
) -> PipelineResult:
    image = np.full((120, 240, 3), 235, dtype=np.uint8)
    cv2.putText(
        image,
        "HCM-UTE",
        (24, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
    )
    resolved_detections = (
        detections
        if detections is not None
        else [
            RecognizedText(
                box=BoundingBox(x_min=20, y_min=35, x_max=160, y_max=75),
                text="HCM-UTE",
                confidence=0.92,
            ),
            RecognizedText(
                box=BoundingBox(x_min=170, y_min=80, x_max=220, y_max=110),
                text="LOW",
                confidence=0.25,
            ),
        ]
    )
    return PipelineResult(
        source_image=image,
        preprocessed_image=image,
        detections=resolved_detections,
        artifacts=[],
        elapsed_ms=12.5,
    )


class FeedbackDatasetStoreTests(unittest.TestCase):
    def test_save_pipeline_result_round_trips_with_icdar_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = FeedbackDatasetStore(Path(tmp_dir) / "feedback_dataset")
            result = _make_sample_pipeline_result()

            record = store.save_pipeline_result(
                result=result,
                min_confidence=0.5,
                sample_id="receipt_01",
            )

            self.assertEqual(record.sample_id, "receipt_01")
            self.assertEqual(record.annotation_count, 1)
            self.assertEqual(record.total_samples, 1)
            self.assertEqual(record.pending_samples, 1)
            self.assertTrue(record.image_path.is_file())
            self.assertTrue(record.gt_path.is_file())

            loaded = ICDAR2015DatasetLoader().load_from_root(
                store.dataset_dir, split="train", source="feedback"
            )
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(loaded[0].annotations), 1)
            ann = loaded[0].annotations[0]
            self.assertEqual(ann.transcription, "HCM-UTE")
            self.assertTrue(ann.legible)
            self.assertEqual(ann.box.as_xyxy(), (20, 35, 160, 75))

    def test_save_verified_sample_rejects_empty_filtered_detections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = FeedbackDatasetStore(Path(tmp_dir) / "feedback_dataset")
            result = _make_sample_pipeline_result()
            with self.assertRaises(ValueError):
                store.save_pipeline_result(result=result, min_confidence=0.99)

    def test_ensure_kaggle_metadata_writes_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = FeedbackDatasetStore(Path(tmp_dir) / "feedback_dataset")
            metadata_path = store.ensure_kaggle_metadata(
                dataset_slug="tien/ocr-feedback-dataset",
                title="OCR Feedback",
            )
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["id"], "tien/ocr-feedback-dataset")
            self.assertEqual(payload["title"], "OCR Feedback")

    def test_save_pipeline_result_uses_preprocessed_image_when_deskew_rotated(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = FeedbackDatasetStore(Path(tmp_dir) / "feedback_dataset")
            source = np.full((120, 240, 3), 240, dtype=np.uint8)
            deskewed = np.full((120, 240, 3), 25, dtype=np.uint8)
            detection = RecognizedText(
                box=BoundingBox(x_min=20, y_min=35, x_max=160, y_max=75),
                text="DESKEWED",
                confidence=0.95,
            )
            rotated_result = PipelineResult(
                source_image=source,
                preprocessed_image=deskewed,
                detections=[detection],
                artifacts=[
                    PipelineStageArtifact(stage_name="preprocess:clahe", image=source),
                    PipelineStageArtifact(
                        stage_name="preprocess:deskew", image=deskewed
                    ),
                ],
                elapsed_ms=8.0,
            )

            record = store.save_pipeline_result(
                rotated_result, min_confidence=0.5, sample_id="skewed_1"
            )
            saved = cv2.imread(str(record.image_path))
            self.assertIsNotNone(saved)
            self.assertLess(float(saved.mean()), 60.0)

            noop_result = PipelineResult(
                source_image=source,
                preprocessed_image=deskewed,
                detections=[detection],
                artifacts=[
                    PipelineStageArtifact(stage_name="preprocess:clahe", image=source),
                    PipelineStageArtifact(stage_name="preprocess:deskew", image=source),
                ],
                elapsed_ms=8.0,
            )
            noop_record = store.save_pipeline_result(
                noop_result, min_confidence=0.5, sample_id="upright_1"
            )
            noop_saved = cv2.imread(str(noop_record.image_path))
            self.assertIsNotNone(noop_saved)
            self.assertGreater(float(noop_saved.mean()), 200.0)


class FeedbackRetrainWorkflowTests(unittest.TestCase):
    def test_one_click_workflow_batches_then_pushes_and_triggers_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            kernel_dir = root / "kernel"
            kernel_dir.mkdir()
            (kernel_dir / "kernel-metadata.json").write_text("{}", encoding="utf-8")

            runner = _FakeCommandRunner(
                [
                    CommandResult(returncode=1, stdout="", stderr="409 already exists"),
                    CommandResult(returncode=0, stdout="version created", stderr=""),
                    CommandResult(returncode=0, stdout="kernel pushed", stderr=""),
                    CommandResult(returncode=0, stdout="version 2 created", stderr=""),
                    CommandResult(returncode=0, stdout="kernel pushed 2", stderr=""),
                ]
            )
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                dataset_slug="tien/ocr-feedback-dataset",
                kernel_slug="tien/text-cnn-train",
                kernel_dir=kernel_dir,
                min_confidence=0.5,
                batch_sync_threshold=2,
                auto_push_dataset=True,
                auto_trigger_training=True,
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=runner),
            )
            sample = _make_sample_pipeline_result()

            first = workflow.save_and_process(sample, sample_id="sample_1")
            self.assertFalse(first.dataset_pushed)
            self.assertFalse(first.training_triggered)
            self.assertEqual(first.pending_samples, 1)
            self.assertEqual(len(runner.commands), 0)

            second = workflow.save_and_process(sample, sample_id="sample_2")
            self.assertTrue(second.dataset_pushed)
            self.assertTrue(second.training_triggered)
            self.assertEqual(second.synced_sample_count, 2)
            self.assertEqual(second.pending_samples, 0)
            self.assertEqual(runner.commands[0][:3], ["kaggle", "datasets", "create"])
            self.assertEqual(runner.commands[1][:3], ["kaggle", "datasets", "version"])
            self.assertEqual(runner.commands[2][:3], ["kaggle", "kernels", "push"])
            kernel_meta = json.loads(
                (kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8")
            )
            self.assertIn(
                "tien/ocr-feedback-dataset", kernel_meta.get("dataset_sources", [])
            )

            third = workflow.save_and_process(
                sample, sample_id="sample_3", force_sync=True
            )
            self.assertTrue(third.dataset_pushed)
            self.assertTrue(third.training_triggered)
            self.assertEqual(runner.commands[3][:3], ["kaggle", "datasets", "version"])
            self.assertEqual(runner.commands[4][:3], ["kaggle", "kernels", "push"])

    def test_one_click_workflow_preserves_local_sample_when_push_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            runner = _FakeCommandRunner(
                [CommandResult(returncode=1, stdout="", stderr="Unauthorized")]
            )
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                dataset_slug="tien/ocr-feedback-dataset",
                batch_sync_threshold=1,
                auto_push_dataset=True,
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=runner),
            )

            outcome = workflow.save_and_process(
                _make_sample_pipeline_result(), sample_id="offline_1"
            )
            self.assertFalse(outcome.dataset_pushed)
            self.assertEqual(outcome.pending_samples, 1)
            self.assertTrue(outcome.record.image_path.is_file())
            self.assertIsNotNone(outcome.push_result)

    def test_pull_and_reload_weights_updates_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            runner = _PullWeightsCommandRunner("outputs/best_text_cnn.pth")
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                kernel_slug="tien/text-cnn-train",
                weights_output_dir=root / "pulled",
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=runner),
            )
            detector = _StubReloadableDetector()

            result = workflow.pull_and_reload_weights(detector=detector)
            self.assertTrue(result.succeeded)
            self.assertEqual(result.action, "pull_and_reload")
            self.assertIsNotNone(result.artifact_path)
            self.assertEqual(len(detector.reloaded_paths), 1)
            self.assertEqual(detector.reloaded_paths[0].name, "best_text_cnn.pth")

    def test_train_only_feedback_dataset_does_not_leak_into_val_or_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            base_root = root / "base"
            feedback_root = root / "feedback"
            base_store = FeedbackDatasetStore(base_root)
            feedback_store = FeedbackDatasetStore(feedback_root)
            sample = _make_sample_pipeline_result()

            for idx in range(10):
                base_store.save_pipeline_result(
                    sample, min_confidence=0.5, sample_id=f"base_{idx:02d}"
                )
            for idx in range(4):
                feedback_store.save_pipeline_result(
                    sample, min_confidence=0.5, sample_id=f"fb_{idx:02d}"
                )

            base_only_cfg = {
                "datasets": [
                    {"name": "base", "format": "icdar", "root": str(base_root)}
                ],
                "dataset": {
                    "train_ratio": 0.6,
                    "val_ratio": 0.2,
                    "test_ratio": 0.2,
                    "seed": 42,
                },
            }
            with_feedback_cfg = {
                "datasets": [
                    {"name": "base", "format": "icdar", "root": str(base_root)},
                    {
                        "name": "feedback",
                        "format": "icdar",
                        "root": str(feedback_root),
                        "train_only": True,
                    },
                ],
                "dataset": {
                    "train_ratio": 0.6,
                    "val_ratio": 0.2,
                    "test_ratio": 0.2,
                    "seed": 42,
                },
            }

            base_train, base_val, base_test = load_dataset_splits_from_config(
                base_only_cfg
            )
            fb_train, fb_val, fb_test = load_dataset_splits_from_config(
                with_feedback_cfg
            )

            self.assertEqual(
                [item.image_path.name for item in base_val],
                [item.image_path.name for item in fb_val],
            )
            self.assertEqual(
                [item.image_path.name for item in base_test],
                [item.image_path.name for item in fb_test],
            )
            self.assertEqual(len(fb_train), len(base_train) + 4)
            self.assertTrue(all(item.split == "train" for item in fb_train))

    def test_cli_status_returns_zero(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        exit_code = main(
            [
                "status",
                "--base-config",
                str(repo_root / "configs" / "default.yaml"),
                "--override-config",
                str(repo_root / "configs" / "kaggle.yaml"),
            ]
        )
        self.assertEqual(exit_code, 0)

    def test_subprocess_runner_loads_kaggle_token_from_dotenv(self) -> None:
        import sys

        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(
                "KAGGLE_API_TOKEN=KGAT_test_token_123\n",
                encoding="utf-8",
            )
            runner = SubprocessCommandRunner(env_file=env_path)
            result = runner.run(
                [
                    sys.executable,
                    "-c",
                    "import os; print(os.environ.get('KAGGLE_API_TOKEN', ''))",
                ]
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout.strip(), "KGAT_test_token_123")

    def test_check_training_status_parses_running_and_failure_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            runner = _FakeCommandRunner(
                [
                    CommandResult(
                        returncode=0,
                        stdout=(
                            "tiennguyen2312/xlas-hcm-ute has status "
                            '"KernelWorkerStatus.RUNNING"'
                        ),
                        stderr="",
                    ),
                    CommandResult(
                        returncode=0,
                        stdout=(
                            "tiennguyen2312/xlas-hcm-ute has status "
                            '"KernelWorkerStatus.ERROR"\n'
                            'Failure message: "Out of memory"'
                        ),
                        stderr="",
                    ),
                ]
            )
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                kernel_slug="tiennguyen2312/xlas-hcm-ute",
            )
            client = KaggleSyncClient(config=config, runner=runner)

            running = client.check_training_status()
            self.assertTrue(running.succeeded)
            self.assertEqual(running.status, "running")
            self.assertFalse(running.is_finished)

            failed = client.check_training_status()
            self.assertTrue(failed.succeeded)
            self.assertEqual(failed.status, "error")
            self.assertTrue(failed.is_failed)
            self.assertEqual(failed.failure_message, "Out of memory")

    def test_wait_and_pull_weights_polls_until_complete_and_reloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            weights_target = root / "pulled"
            observed_statuses: list[str] = []
            sleep_calls: list[float] = []

            class _PollingRunner:
                def __init__(self) -> None:
                    self._poll_count = 0

                def run(
                    self, command: list[str], cwd: Path | None = None
                ) -> CommandResult:
                    if command[1:3] == ["kernels", "status"]:
                        self._poll_count += 1
                        if self._poll_count == 1:
                            return CommandResult(
                                returncode=0,
                                stdout=(
                                    "tiennguyen2312/xlas-hcm-ute has status "
                                    '"KernelWorkerStatus.QUEUED"'
                                ),
                                stderr="",
                            )
                        if self._poll_count == 2:
                            return CommandResult(
                                returncode=0,
                                stdout=(
                                    "tiennguyen2312/xlas-hcm-ute has status "
                                    '"KernelWorkerStatus.RUNNING"'
                                ),
                                stderr="",
                            )
                        return CommandResult(
                            returncode=0,
                            stdout=(
                                "tiennguyen2312/xlas-hcm-ute has status "
                                '"KernelWorkerStatus.COMPLETE"'
                            ),
                            stderr="",
                        )
                    artifact = weights_target / "outputs" / "best_text_cnn.pth"
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    artifact.write_bytes(b"new-weights")
                    return CommandResult(returncode=0, stdout="ok", stderr="")

            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                kernel_slug="tiennguyen2312/xlas-hcm-ute",
                weights_output_dir=weights_target,
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=_PollingRunner()),
            )
            detector = _StubReloadableDetector()

            result = workflow.wait_and_pull_weights(
                detector=detector,
                poll_interval_seconds=10.0,
                timeout_seconds=60.0,
                sleep_fn=sleep_calls.append,
                on_status=lambda status_item: observed_statuses.append(
                    status_item.status
                ),
            )

            self.assertTrue(result.succeeded)
            self.assertEqual(result.action, "pull_and_reload")
            self.assertEqual(observed_statuses, ["queued", "running", "complete"])
            self.assertEqual(sleep_calls, [10.0, 10.0])
            self.assertEqual(len(detector.reloaded_paths), 1)

    def test_wait_and_pull_weights_stops_on_error_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            error_runner = _FakeCommandRunner(
                [
                    CommandResult(
                        returncode=0,
                        stdout=(
                            "tiennguyen2312/xlas-hcm-ute has status "
                            '"KernelWorkerStatus.ERROR"\n'
                            'Failure message: "Crash"'
                        ),
                        stderr="",
                    )
                ]
            )
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                kernel_slug="tiennguyen2312/xlas-hcm-ute",
            )
            error_workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=error_runner),
            )
            error_res = error_workflow.wait_and_pull_weights(
                poll_interval_seconds=5.0,
                timeout_seconds=30.0,
                sleep_fn=lambda _: None,
            )
            self.assertFalse(error_res.succeeded)
            self.assertIn("error", error_res.message)

            timeout_runner = _FakeCommandRunner(
                [
                    CommandResult(
                        returncode=0,
                        stdout=(
                            "tiennguyen2312/xlas-hcm-ute has status "
                            '"KernelWorkerStatus.RUNNING"'
                        ),
                        stderr="",
                    )
                    for _ in range(3)
                ]
            )
            timeout_workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=timeout_runner),
            )
            timeout_res = timeout_workflow.wait_and_pull_weights(
                poll_interval_seconds=10.0,
                timeout_seconds=10.0,
                sleep_fn=lambda _: None,
            )
            self.assertFalse(timeout_res.succeeded)
            self.assertIn("Timed out", timeout_res.message)

    def test_wait_and_pull_weights_stops_early_when_cancelled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            runner = _FakeCommandRunner(
                [
                    CommandResult(
                        returncode=0,
                        stdout=(
                            "tiennguyen2312/xlas-hcm-ute has status "
                            '"KernelWorkerStatus.RUNNING"'
                        ),
                        stderr="",
                    )
                ]
            )
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                kernel_slug="tiennguyen2312/xlas-hcm-ute",
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=runner),
            )
            stop_flag = {"cancelled": False}

            def _cancel_on_sleep(_duration: float) -> None:
                stop_flag["cancelled"] = True

            result = workflow.wait_and_pull_weights(
                poll_interval_seconds=30.0,
                timeout_seconds=120.0,
                sleep_fn=_cancel_on_sleep,
                should_stop=lambda: stop_flag["cancelled"],
            )
            self.assertFalse(result.succeeded)
            self.assertIn("Cancelled", result.message)
            self.assertEqual(len(runner.commands), 1)

    def test_flush_pending_on_exit_skips_empty_and_pushes_remainder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            runner = _FakeCommandRunner(
                [
                    CommandResult(returncode=0, stdout="created", stderr=""),
                ]
            )
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback_dataset",
                dataset_slug="tiennguyen2312/ocr-feedback-dataset",
                batch_sync_threshold=10,
                auto_push_dataset=True,
                auto_trigger_training=False,
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=runner),
            )

            self.assertIsNone(workflow.flush_pending_on_exit())
            workflow.save_and_process(_make_sample_pipeline_result(), sample_id="rem_1")
            self.assertEqual(len(runner.commands), 0)

            flushed = workflow.flush_pending_on_exit()
            self.assertIsNotNone(flushed)
            assert flushed is not None
            push_res, train_res = flushed
            self.assertTrue(push_res.succeeded)
            self.assertIsNone(train_res)
            self.assertEqual(workflow.store.get_sync_state()["pending_samples"], 0)

    def test_flush_pending_on_exit_respects_disabled_auto_push(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            runner = _FakeCommandRunner([])
            config = KaggleSyncConfig(
                dataset_dir=Path(tmp_dir) / "feedback_dataset",
                dataset_slug="owner/ocr-feedback",
                auto_push_dataset=False,
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=runner),
            )
            workflow.save_and_process(_make_sample_pipeline_result())

            self.assertFalse(workflow.needs_exit_sync())
            self.assertIsNone(workflow.flush_pending_on_exit())
            self.assertEqual(runner.commands, [])
            self.assertEqual(workflow.pending_samples, 1)

    def test_save_without_sync_permission_keeps_full_batch_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            runner = _FakeCommandRunner([])
            config = KaggleSyncConfig(
                dataset_dir=Path(tmp_dir) / "feedback_dataset",
                dataset_slug="owner/ocr-feedback",
                batch_sync_threshold=1,
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(config=config, runner=runner),
            )
            outcome = workflow.save_and_process(
                _make_sample_pipeline_result(), allow_sync=False
            )

            self.assertFalse(outcome.dataset_pushed)
            self.assertEqual(outcome.pending_samples, 1)
            self.assertEqual(runner.commands, [])


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class HybridDetectorReloadTests(unittest.TestCase):
    def test_reload_weights_updates_model_parameters(self) -> None:
        import torch

        from src.detection.text_region_cnn import HybridCNNTextDetector, TextRegionCNN

        with tempfile.TemporaryDirectory() as tmp_dir:
            weights_path = Path(tmp_dir) / "best_text_cnn.pth"
            source_model = TextRegionCNN(input_size=(32, 64))
            with torch.no_grad():
                for param in source_model.parameters():
                    param.fill_(0.125)
            torch.save({"model_state_dict": source_model.state_dict()}, weights_path)

            detector = HybridCNNTextDetector(
                model=TextRegionCNN(input_size=(32, 64)), device="cpu"
            )
            detector.reload_weights(weights_path)

            first_param = next(detector._model.parameters())
            self.assertTrue(
                torch.allclose(first_param, torch.full_like(first_param, 0.125))
            )


if __name__ == "__main__":
    unittest.main()
