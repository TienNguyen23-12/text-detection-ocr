import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import cv2
import numpy as np

from src.core.image_utils import validate_image
from src.core.models import BoundingBox, PipelineResult, RecognizedText
from src.pipeline.config_loader import load_merged_config


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class CommandRunner(Protocol):
    def run(self, command: list[str], cwd: Path | None = None) -> CommandResult: ...


class WeightReloadableDetector(Protocol):
    def reload_weights(self, weights_path: str | Path) -> None: ...


def _parse_dotenv_file(env_path: Path) -> dict[str, str]:
    if not env_path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", maxsplit=1)
        clean_key = key.strip()
        if clean_key.startswith("export "):
            clean_key = clean_key[7:].strip()
        clean_value = raw_value.strip().strip("'\"")
        if clean_key:
            values[clean_key] = clean_value
    return values


class SubprocessCommandRunner:
    def __init__(self, env_file: Path | None = None) -> None:
        self._env_file = env_file

    def run(self, command: list[str], cwd: Path | None = None) -> CommandResult:
        resolved_command = list(command)
        if resolved_command:
            resolved_command[0] = self._resolve_executable(resolved_command[0])
        process_env = self._build_environment(cwd)
        try:
            completed = subprocess.run(
                resolved_command,
                cwd=str(cwd) if cwd is not None else None,
                env=process_env,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            return CommandResult(
                returncode=127,
                stdout="",
                stderr=f"Command not found: {resolved_command[0]} ({exc})",
            )
        return CommandResult(
            returncode=int(completed.returncode),
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    def _build_environment(self, cwd: Path | None) -> dict[str, str]:
        env = dict(os.environ)
        candidates: list[Path] = []
        if self._env_file is not None:
            candidates.append(self._env_file)
        else:
            if cwd is not None:
                candidates.append(Path(cwd) / ".env")
            candidates.append(Path.cwd() / ".env")
            candidates.append(Path(__file__).resolve().parents[2] / ".env")
        for candidate in candidates:
            parsed = _parse_dotenv_file(candidate)
            if not parsed:
                continue
            for key, value in parsed.items():
                env.setdefault(key, value)
            break
        return env

    def _resolve_executable(self, executable: str) -> str:
        if shutil.which(executable) is not None:
            return executable
        scripts_dir = Path(sys.executable).resolve().parent
        for candidate_name in (executable, f"{executable}.exe"):
            candidate = scripts_dir / candidate_name
            if candidate.is_file():
                return str(candidate)
        return executable


@dataclass(frozen=True)
class KaggleSyncConfig:
    dataset_dir: Path = Path("data/feedback_dataset")
    dataset_slug: str = ""
    dataset_title: str = "OCR Verified Feedback Dataset"
    kernel_slug: str = ""
    kernel_dir: Path | None = None
    weights_output_dir: Path = Path("outputs")
    weights_filename: str = "best_text_cnn.pth"
    kaggle_executable: str = "kaggle"
    min_confidence: float = 0.0
    batch_sync_threshold: int = 10
    auto_push_dataset: bool = True
    auto_trigger_training: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        if self.batch_sync_threshold <= 0:
            raise ValueError("batch_sync_threshold must be > 0")
        if not self.weights_filename.strip():
            raise ValueError("weights_filename must be non-empty")

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> "KaggleSyncConfig":
        sync_cfg = config.get("feedback_sync", {})
        raw_kernel_dir = sync_cfg.get("kernel_dir")
        kernel_dir = Path(raw_kernel_dir) if raw_kernel_dir else None
        return cls(
            dataset_dir=Path(sync_cfg.get("dataset_dir", "data/feedback_dataset")),
            dataset_slug=str(sync_cfg.get("dataset_slug", "")).strip(),
            dataset_title=str(
                sync_cfg.get("dataset_title", "OCR Verified Feedback Dataset")
            ).strip(),
            kernel_slug=str(sync_cfg.get("kernel_slug", "")).strip(),
            kernel_dir=kernel_dir,
            weights_output_dir=Path(sync_cfg.get("weights_output_dir", "outputs")),
            weights_filename=str(
                sync_cfg.get("weights_filename", "best_text_cnn.pth")
            ).strip(),
            kaggle_executable=str(sync_cfg.get("kaggle_executable", "kaggle")).strip(),
            min_confidence=float(sync_cfg.get("min_confidence", 0.0)),
            batch_sync_threshold=int(sync_cfg.get("batch_sync_threshold", 10)),
            auto_push_dataset=bool(sync_cfg.get("auto_push_dataset", True)),
            auto_trigger_training=bool(sync_cfg.get("auto_trigger_training", False)),
        )


@dataclass(frozen=True)
class FeedbackSampleRecord:
    sample_id: str
    image_path: Path
    gt_path: Path
    annotation_count: int
    total_samples: int
    pending_samples: int


@dataclass(frozen=True)
class SyncActionResult:
    action: str
    succeeded: bool
    message: str
    artifact_path: Path | None = None


@dataclass(frozen=True)
class KernelStatusResult:
    status: str
    raw_status: str
    succeeded: bool
    message: str
    failure_message: str = ""

    @property
    def is_complete(self) -> bool:
        return self.status == "complete"

    @property
    def is_failed(self) -> bool:
        return self.status in {"error", "cancelled", "cancelacknowledged"}

    @property
    def is_finished(self) -> bool:
        return self.is_complete or self.is_failed


@dataclass(frozen=True)
class FeedbackWorkflowResult:
    record: FeedbackSampleRecord
    dataset_pushed: bool
    training_triggered: bool
    synced_sample_count: int
    pending_samples: int
    status_message: str
    push_result: SyncActionResult | None = None
    train_result: SyncActionResult | None = None


def _clip_box_to_image(
    box: BoundingBox,
    width: int,
    height: int,
) -> tuple[tuple[int, int], ...] | None:
    if box.polygon is not None and len(box.polygon) == 4:
        clipped_points = tuple(
            (
                max(0, min(width - 1, int(round(px)))),
                max(0, min(height - 1, int(round(py)))),
            )
            for px, py in box.polygon
        )
        xs = [point[0] for point in clipped_points]
        ys = [point[1] for point in clipped_points]
        if max(xs) <= min(xs) or max(ys) <= min(ys):
            return None
        return clipped_points

    x_min = max(0, min(width - 1, box.x_min))
    y_min = max(0, min(height - 1, box.y_min))
    x_max = max(0, min(width - 1, box.x_max))
    y_max = max(0, min(height - 1, box.y_max))
    if x_max <= x_min or y_max <= y_min:
        return None
    return (
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    )


def _format_icdar_line(
    quad: tuple[tuple[int, int], ...],
    transcription: str,
) -> str:
    cleaned_text = " ".join(transcription.replace("\r", " ").replace("\n", " ").split())
    text_token = cleaned_text if cleaned_text else "###"
    coords = ",".join(f"{px},{py}" for px, py in quad)
    return f"{coords},{text_token}"


class FeedbackDatasetStore:
    _IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})

    def __init__(self, dataset_dir: str | Path) -> None:
        self._dataset_dir = Path(dataset_dir)
        self._images_dir = self._dataset_dir / "images"
        self._gt_dir = self._dataset_dir / "gt"
        self._state_path = self._dataset_dir / "sync_state.json"

    @property
    def dataset_dir(self) -> Path:
        return self._dataset_dir

    @property
    def images_dir(self) -> Path:
        return self._images_dir

    @property
    def gt_dir(self) -> Path:
        return self._gt_dir

    def save_pipeline_result(
        self,
        result: PipelineResult,
        min_confidence: float = 0.0,
        detections_override: list[RecognizedText] | None = None,
        sample_id: str | None = None,
    ) -> FeedbackSampleRecord:
        detections = (
            detections_override
            if detections_override is not None
            else result.detections
        )
        aligned_image = self._select_aligned_image(result)
        return self.save_verified_sample(
            image=aligned_image,
            detections=detections,
            min_confidence=min_confidence,
            sample_id=sample_id,
        )

    def _select_aligned_image(self, result: PipelineResult) -> np.ndarray:
        if result.preprocessed_image.shape[:2] != result.source_image.shape[:2]:
            return result.preprocessed_image
        preprocess_stages = [
            item
            for item in result.artifacts
            if item.stage_name.startswith("preprocess:")
        ]
        for idx, stage in enumerate(preprocess_stages):
            if stage.stage_name != "preprocess:deskew":
                continue
            prev_image = (
                result.source_image if idx == 0 else preprocess_stages[idx - 1].image
            )
            if not np.array_equal(prev_image, stage.image):
                return result.preprocessed_image
        return result.source_image

    def save_verified_sample(
        self,
        image: np.ndarray,
        detections: list[RecognizedText],
        min_confidence: float = 0.0,
        sample_id: str | None = None,
    ) -> FeedbackSampleRecord:
        validate_image(image)
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")

        height, width = image.shape[:2]
        gt_lines: list[str] = []
        for item in detections:
            if item.confidence < min_confidence:
                continue
            quad = _clip_box_to_image(item.box, width=width, height=height)
            if quad is None:
                continue
            gt_lines.append(_format_icdar_line(quad, item.text))

        if not gt_lines:
            raise ValueError(
                "No valid verified detections remain after confidence and "
                "bounds filtering"
            )

        self._images_dir.mkdir(parents=True, exist_ok=True)
        self._gt_dir.mkdir(parents=True, exist_ok=True)

        resolved_id = self._resolve_sample_id(sample_id)
        image_path = self._images_dir / f"{resolved_id}.jpg"
        gt_path = self._gt_dir / f"gt_{resolved_id}.txt"

        if not cv2.imwrite(str(image_path), image):
            raise OSError(f"Failed to write feedback image to {image_path}")
        gt_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

        state = self.get_sync_state()
        pending = int(state.get("pending_samples", 0)) + 1
        state["pending_samples"] = pending
        self._write_sync_state(state)

        return FeedbackSampleRecord(
            sample_id=resolved_id,
            image_path=image_path,
            gt_path=gt_path,
            annotation_count=len(gt_lines),
            total_samples=self.count_samples(),
            pending_samples=pending,
        )

    def ensure_kaggle_metadata(self, dataset_slug: str, title: str) -> Path:
        slug = dataset_slug.strip()
        if "/" not in slug:
            raise ValueError("dataset_slug must use 'username/dataset-name' format")
        self._dataset_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = self._dataset_dir / "dataset-metadata.json"
        payload = {
            "title": title.strip() or "OCR Verified Feedback Dataset",
            "id": slug,
            "licenses": [{"name": "CC0-1.0"}],
        }
        metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return metadata_path

    def count_samples(self) -> int:
        if not self._images_dir.is_dir():
            return 0
        return sum(
            1
            for path in self._images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self._IMAGE_EXTENSIONS
        )

    def get_sync_state(self) -> dict[str, Any]:
        default_state: dict[str, Any] = {
            "pending_samples": 0,
            "dataset_created": False,
            "total_synced": 0,
            "last_synced_at": None,
        }
        if not self._state_path.is_file():
            return default_state
        loaded = json.loads(self._state_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return default_state
        return {**default_state, **loaded}

    def mark_synced(self, synced_count: int) -> None:
        state = self.get_sync_state()
        state["pending_samples"] = 0
        state["dataset_created"] = True
        state["total_synced"] = max(0, int(synced_count))
        state["last_synced_at"] = datetime.now(UTC).isoformat()
        self._write_sync_state(state)

    def _resolve_sample_id(self, sample_id: str | None) -> str:
        if sample_id is not None and sample_id.strip():
            cleaned = "".join(
                char if char.isalnum() or char in {"_", "-"} else "_"
                for char in sample_id.strip()
            )
            if cleaned:
                return cleaned
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        return f"feedback_{timestamp}_{uuid4().hex[:8]}"

    def _write_sync_state(self, state: dict[str, Any]) -> None:
        self._dataset_dir.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


class KaggleSyncClient:
    def __init__(
        self,
        config: KaggleSyncConfig,
        runner: CommandRunner | None = None,
    ) -> None:
        self._config = config
        self._runner: CommandRunner = (
            runner if runner is not None else SubprocessCommandRunner()
        )

    def push_dataset(
        self,
        store: FeedbackDatasetStore,
        version_message: str | None = None,
    ) -> SyncActionResult:
        if not self._config.dataset_slug:
            return SyncActionResult(
                action="push_dataset",
                succeeded=False,
                message="Kaggle dataset_slug is not configured",
            )
        total_samples = store.count_samples()
        if total_samples == 0:
            return SyncActionResult(
                action="push_dataset",
                succeeded=False,
                message="Feedback dataset has no verified samples to upload",
            )

        store.ensure_kaggle_metadata(
            dataset_slug=self._config.dataset_slug,
            title=self._config.dataset_title,
        )
        message = (
            version_message
            if version_message is not None and version_message.strip()
            else f"Add verified OCR feedback samples (total={total_samples})"
        )

        state = store.get_sync_state()
        if bool(state.get("dataset_created", False)):
            result = self._run_dataset_version(store.dataset_dir, message)
        else:
            result = self._run_dataset_create(store.dataset_dir)
            if result.returncode != 0 and self._indicates_existing_dataset(result):
                result = self._run_dataset_version(store.dataset_dir, message)

        if result.returncode != 0:
            error_detail = (result.stderr or result.stdout).strip()
            return SyncActionResult(
                action="push_dataset",
                succeeded=False,
                message=error_detail or "Kaggle dataset push failed",
            )

        store.mark_synced(total_samples)
        return SyncActionResult(
            action="push_dataset",
            succeeded=True,
            message=(
                f"Uploaded {total_samples} feedback samples to "
                f"{self._config.dataset_slug}"
            ),
            artifact_path=store.dataset_dir,
        )

    def trigger_training(self) -> SyncActionResult:
        if self._config.kernel_dir is None:
            return SyncActionResult(
                action="trigger_training",
                succeeded=False,
                message="Kaggle kernel_dir is not configured",
            )
        kernel_dir = Path(self._config.kernel_dir)
        metadata_file = kernel_dir / "kernel-metadata.json"
        if not metadata_file.is_file():
            return SyncActionResult(
                action="trigger_training",
                succeeded=False,
                message=f"kernel-metadata.json not found in {kernel_dir}",
            )

        if self._config.dataset_slug:
            self._ensure_kernel_dataset_source(metadata_file, self._config.dataset_slug)

        command = [
            self._config.kaggle_executable,
            "kernels",
            "push",
            "-p",
            str(kernel_dir),
        ]
        result = self._runner.run(command)
        if result.returncode != 0:
            error_detail = (result.stderr or result.stdout).strip()
            return SyncActionResult(
                action="trigger_training",
                succeeded=False,
                message=error_detail or "Kaggle kernel push failed",
            )

        return SyncActionResult(
            action="trigger_training",
            succeeded=True,
            message=f"Triggered Kaggle retraining kernel from {kernel_dir}",
            artifact_path=kernel_dir,
        )

    def pull_weights(self, output_dir: Path | None = None) -> SyncActionResult:
        if not self._config.kernel_slug:
            return SyncActionResult(
                action="pull_weights",
                succeeded=False,
                message="Kaggle kernel_slug is not configured",
            )

        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else self._config.weights_output_dir
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        command = [
            self._config.kaggle_executable,
            "kernels",
            "output",
            self._config.kernel_slug,
            "-p",
            str(target_dir),
        ]
        result = self._runner.run(command)
        if result.returncode != 0:
            error_detail = (result.stderr or result.stdout).strip()
            return SyncActionResult(
                action="pull_weights",
                succeeded=False,
                message=error_detail or "Kaggle weights download failed",
            )

        weights_path = self._find_downloaded_weights(target_dir)
        if weights_path is None:
            return SyncActionResult(
                action="pull_weights",
                succeeded=False,
                message=(
                    f"Weights file '{self._config.weights_filename}' not found "
                    f"under {target_dir}"
                ),
            )

        return SyncActionResult(
            action="pull_weights",
            succeeded=True,
            message=f"Downloaded updated weights to {weights_path}",
            artifact_path=weights_path,
        )

    def check_training_status(self) -> KernelStatusResult:
        if not self._config.kernel_slug:
            return KernelStatusResult(
                status="unknown",
                raw_status="",
                succeeded=False,
                message="Kaggle kernel_slug is not configured",
            )

        command = [
            self._config.kaggle_executable,
            "kernels",
            "status",
            self._config.kernel_slug,
        ]
        result = self._runner.run(command)
        combined = f"{result.stdout}\n{result.stderr}".strip()
        if result.returncode != 0:
            return KernelStatusResult(
                status="unknown",
                raw_status="",
                succeeded=False,
                message=combined or "Kaggle kernel status check failed",
            )

        status_match = re.search(r'has status\s+"([^"]+)"', combined, re.IGNORECASE)
        raw_status = status_match.group(1).strip() if status_match else combined
        normalized = raw_status.rsplit(".", maxsplit=1)[-1].strip().lower()
        if not normalized:
            normalized = "unknown"

        failure_match = re.search(
            r'Failure message:\s*"([^"]*)"', combined, re.IGNORECASE
        )
        failure_message = failure_match.group(1).strip() if failure_match else ""

        message = f"Kernel '{self._config.kernel_slug}' status: {normalized}"
        if failure_message:
            message = f"{message} ({failure_message})"

        return KernelStatusResult(
            status=normalized,
            raw_status=raw_status,
            succeeded=True,
            message=message,
            failure_message=failure_message,
        )

    def _ensure_kernel_dataset_source(
        self,
        metadata_file: Path,
        dataset_slug: str,
    ) -> None:
        payload = json.loads(metadata_file.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return
        sources = payload.get("dataset_sources")
        if not isinstance(sources, list):
            sources = []
        if dataset_slug not in sources:
            sources.append(dataset_slug)
            payload["dataset_sources"] = sources
            metadata_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _run_dataset_create(self, dataset_dir: Path) -> CommandResult:
        command = [
            self._config.kaggle_executable,
            "datasets",
            "create",
            "-p",
            str(dataset_dir),
            "-r",
            "zip",
        ]
        return self._runner.run(command)

    def _run_dataset_version(self, dataset_dir: Path, message: str) -> CommandResult:
        command = [
            self._config.kaggle_executable,
            "datasets",
            "version",
            "-p",
            str(dataset_dir),
            "-m",
            message,
            "-r",
            "zip",
        ]
        return self._runner.run(command)

    def _indicates_existing_dataset(self, result: CommandResult) -> bool:
        combined = f"{result.stdout} {result.stderr}".lower()
        return "already" in combined or "exists" in combined or "409" in combined

    def _find_downloaded_weights(self, target_dir: Path) -> Path | None:
        direct_path = target_dir / self._config.weights_filename
        if direct_path.is_file():
            return direct_path
        matches = sorted(target_dir.rglob(self._config.weights_filename))
        for candidate in matches:
            if candidate.is_file():
                return candidate
        return None


class FeedbackRetrainWorkflow:
    def __init__(
        self,
        config: KaggleSyncConfig,
        store: FeedbackDatasetStore | None = None,
        kaggle_client: KaggleSyncClient | None = None,
    ) -> None:
        self._config = config
        self._store = (
            store if store is not None else FeedbackDatasetStore(config.dataset_dir)
        )
        self._kaggle_client = (
            kaggle_client if kaggle_client is not None else KaggleSyncClient(config)
        )

    @property
    def store(self) -> FeedbackDatasetStore:
        return self._store

    @property
    def config(self) -> KaggleSyncConfig:
        return self._config

    @property
    def pending_samples(self) -> int:
        return int(self._store.get_sync_state().get("pending_samples", 0))

    @property
    def _auto_sync_enabled(self) -> bool:
        return self._config.auto_push_dataset and bool(self._config.dataset_slug)

    def needs_batch_sync(self, pending_samples: int) -> bool:
        return (
            self._auto_sync_enabled
            and pending_samples >= self._config.batch_sync_threshold
        )

    def needs_exit_sync(self) -> bool:
        return self._auto_sync_enabled and self.pending_samples > 0

    def save_and_process(
        self,
        result: PipelineResult,
        detections_override: list[RecognizedText] | None = None,
        force_sync: bool = False,
        trigger_training: bool | None = None,
        sample_id: str | None = None,
        allow_sync: bool = True,
    ) -> FeedbackWorkflowResult:
        record = self._store.save_pipeline_result(
            result=result,
            min_confidence=self._config.min_confidence,
            detections_override=detections_override,
            sample_id=sample_id,
        )
        should_push = force_sync or (
            allow_sync and self.needs_batch_sync(record.pending_samples)
        )
        if not should_push:
            return FeedbackWorkflowResult(
                record=record,
                dataset_pushed=False,
                training_triggered=False,
                synced_sample_count=0,
                pending_samples=record.pending_samples,
                status_message=(
                    f"Saved sample '{record.sample_id}' "
                    f"({record.pending_samples}/{self._config.batch_sync_threshold} "
                    "pending before Kaggle sync)"
                ),
            )

        push_result = self._kaggle_client.push_dataset(self._store)
        if not push_result.succeeded:
            return FeedbackWorkflowResult(
                record=record,
                dataset_pushed=False,
                training_triggered=False,
                synced_sample_count=0,
                pending_samples=record.pending_samples,
                status_message=(
                    f"Saved sample '{record.sample_id}' locally, "
                    f"but Kaggle sync failed: {push_result.message}"
                ),
                push_result=push_result,
            )

        should_train = (
            trigger_training
            if trigger_training is not None
            else self._config.auto_trigger_training
        )
        train_result: SyncActionResult | None = None
        training_triggered = False
        if should_train and self._config.kernel_dir is not None:
            train_result = self._kaggle_client.trigger_training()
            training_triggered = train_result.succeeded

        status_parts = [
            f"Saved sample '{record.sample_id}' and pushed "
            f"{record.total_samples} samples to Kaggle"
        ]
        if train_result is not None:
            status_parts.append(train_result.message)

        return FeedbackWorkflowResult(
            record=record,
            dataset_pushed=True,
            training_triggered=training_triggered,
            synced_sample_count=record.total_samples,
            pending_samples=0,
            status_message="; ".join(status_parts),
            push_result=push_result,
            train_result=train_result,
        )

    def sync_pending_dataset(
        self,
        version_message: str | None = None,
        trigger_training: bool | None = None,
    ) -> tuple[SyncActionResult, SyncActionResult | None]:
        push_result = self._kaggle_client.push_dataset(
            self._store, version_message=version_message
        )
        if not push_result.succeeded:
            return push_result, None
        should_train = (
            trigger_training
            if trigger_training is not None
            else self._config.auto_trigger_training
        )
        if should_train and self._config.kernel_dir is not None:
            return push_result, self._kaggle_client.trigger_training()
        return push_result, None

    def pull_and_reload_weights(
        self,
        detector: WeightReloadableDetector | None = None,
        output_dir: Path | None = None,
    ) -> SyncActionResult:
        pull_result = self._kaggle_client.pull_weights(output_dir=output_dir)
        if not pull_result.succeeded or pull_result.artifact_path is None:
            return pull_result
        if detector is not None:
            detector.reload_weights(pull_result.artifact_path)
            return SyncActionResult(
                action="pull_and_reload",
                succeeded=True,
                message=f"Reloaded detector weights from {pull_result.artifact_path}",
                artifact_path=pull_result.artifact_path,
            )
        return pull_result

    def check_training_status(self) -> KernelStatusResult:
        return self._kaggle_client.check_training_status()

    def flush_pending_on_exit(
        self,
        version_message: str | None = None,
        trigger_training: bool | None = None,
    ) -> tuple[SyncActionResult, SyncActionResult | None] | None:
        if not self.needs_exit_sync():
            return None
        return self.sync_pending_dataset(
            version_message=version_message,
            trigger_training=trigger_training,
        )

    def wait_and_pull_weights(
        self,
        detector: WeightReloadableDetector | None = None,
        output_dir: Path | None = None,
        poll_interval_seconds: float = 30.0,
        timeout_seconds: float = 1800.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_status: Callable[[KernelStatusResult], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> SyncActionResult:
        if poll_interval_seconds < 0.0:
            raise ValueError("poll_interval_seconds must be >= 0")
        if timeout_seconds < 0.0:
            raise ValueError("timeout_seconds must be >= 0")

        elapsed = 0.0
        while True:
            if should_stop is not None and should_stop():
                return SyncActionResult(
                    action="wait_and_pull",
                    succeeded=False,
                    message="Cancelled waiting for Kaggle training",
                )
            status_result = self.check_training_status()
            if on_status is not None:
                on_status(status_result)
            if not status_result.succeeded:
                return SyncActionResult(
                    action="wait_and_pull",
                    succeeded=False,
                    message=status_result.message,
                )
            if status_result.is_complete:
                return self.pull_and_reload_weights(
                    detector=detector,
                    output_dir=output_dir,
                )
            if status_result.is_failed:
                return SyncActionResult(
                    action="wait_and_pull",
                    succeeded=False,
                    message=status_result.message,
                )
            if elapsed >= timeout_seconds:
                return SyncActionResult(
                    action="wait_and_pull",
                    succeeded=False,
                    message=(
                        f"Timed out after {timeout_seconds:.0f}s waiting for "
                        f"'{self._config.kernel_slug}' "
                        f"(last status: {status_result.status})"
                    ),
                )
            sleep_step = min(poll_interval_seconds, max(0.0, timeout_seconds - elapsed))
            if sleep_step > 0.0:
                if self._sleep_interruptibly(sleep_step, sleep_fn, should_stop):
                    return SyncActionResult(
                        action="wait_and_pull",
                        succeeded=False,
                        message="Cancelled waiting for Kaggle training",
                    )
            elapsed += max(sleep_step, poll_interval_seconds, 1.0)

    def _sleep_interruptibly(
        self,
        duration: float,
        sleep_fn: Callable[[float], None],
        should_stop: Callable[[], bool] | None,
    ) -> bool:
        if should_stop is None or sleep_fn is not time.sleep:
            sleep_fn(duration)
            return bool(should_stop()) if should_stop is not None else False
        remaining = duration
        while remaining > 0.0:
            if should_stop():
                return True
            chunk = min(0.25, remaining)
            sleep_fn(chunk)
            remaining -= chunk
        return should_stop()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage verified OCR feedback samples and Kaggle retraining sync"
    )
    parser.add_argument(
        "action",
        choices=["status", "push", "train", "kernel-status", "wait-pull", "pull"],
    )
    parser.add_argument(
        "--base-config", type=Path, default=Path("configs/default.yaml")
    )
    parser.add_argument(
        "--override-config", type=Path, default=Path("configs/kaggle.yaml")
    )
    parser.add_argument("--dataset-slug", type=str, default=None)
    parser.add_argument("--kernel-slug", type=str, default=None)
    parser.add_argument("--kernel-dir", type=Path, default=None)
    parser.add_argument("--message", type=str, default=None)
    parser.add_argument("--trigger-train", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=30.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {"feedback_sync": {}}
    if args.dataset_slug is not None:
        overrides["feedback_sync"]["dataset_slug"] = args.dataset_slug
    if args.kernel_slug is not None:
        overrides["feedback_sync"]["kernel_slug"] = args.kernel_slug
    if args.kernel_dir is not None:
        overrides["feedback_sync"]["kernel_dir"] = str(args.kernel_dir)

    override_cfg = args.override_config if args.override_config.is_file() else None
    merged = load_merged_config(
        base_config_path=args.base_config,
        override_config_path=override_cfg,
        overrides=overrides if overrides["feedback_sync"] else None,
    )
    sync_config = KaggleSyncConfig.from_config_dict(merged)
    workflow = FeedbackRetrainWorkflow(config=sync_config)

    if args.action == "status":
        state = workflow.store.get_sync_state()
        print(
            json.dumps(
                {
                    "dataset_dir": str(workflow.store.dataset_dir),
                    "total_samples": workflow.store.count_samples(),
                    "pending_samples": state["pending_samples"],
                    "dataset_created": state["dataset_created"],
                    "last_synced_at": state["last_synced_at"],
                },
                indent=2,
            )
        )
        return 0

    if args.action == "push":
        push_res, train_res = workflow.sync_pending_dataset(
            version_message=args.message,
            trigger_training=args.trigger_train or None,
        )
        print(push_res.message)
        if train_res is not None:
            print(train_res.message)
            return 0 if (push_res.succeeded and train_res.succeeded) else 1
        return 0 if push_res.succeeded else 1

    if args.action == "train":
        train_res = KaggleSyncClient(sync_config).trigger_training()
        print(train_res.message)
        return 0 if train_res.succeeded else 1

    if args.action == "kernel-status":
        status_res = workflow.check_training_status()
        print(status_res.message)
        return 0 if status_res.succeeded else 1

    if args.action == "wait-pull":
        wait_res = workflow.wait_and_pull_weights(
            poll_interval_seconds=args.poll_interval,
            timeout_seconds=args.timeout,
            on_status=lambda item: print(item.message, flush=True),
        )
        print(wait_res.message)
        return 0 if wait_res.succeeded else 1

    pull_res = workflow.pull_and_reload_weights()
    print(pull_res.message)
    return 0 if pull_res.succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
