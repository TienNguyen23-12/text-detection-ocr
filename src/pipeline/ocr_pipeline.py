from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from src.core.image_utils import (
    compose_transforms,
    crop_bounding_box,
    draw_ocr_overlay,
    sort_boxes_reading_order,
    validate_image,
)
from src.core.interfaces import BasePreprocessor, BaseTextDetector, BaseTextRecognizer
from src.core.models import (
    BoundingBox,
    PipelineResult,
    PipelineStageArtifact,
    RecognizedText,
)


def build_preprocess_artifact(
    stage_name: str, previous: np.ndarray, current: np.ndarray
) -> PipelineStageArtifact:
    return PipelineStageArtifact(
        stage_name=stage_name,
        image=current.copy(),
        metadata={"unchanged": int(np.array_equal(previous, current))},
    )


class TextDetectionOCRPipeline:
    def __init__(
        self,
        preprocessors: list[BasePreprocessor],
        detector: BaseTextDetector,
        recognizer: BaseTextRecognizer,
        roi_preprocessors: list[BasePreprocessor] | None = None,
        roi_padding_px: int = 4,
        roi_padding_x: int | None = None,
        roi_padding_y: int | None = None,
        overlay_label_mode: str = "full",
        ocr_skip_stages: tuple[str, ...] = (),
    ) -> None:
        self._preprocessors = list(preprocessors)
        self._detector = detector
        self._recognizer = recognizer
        self._roi_preprocessors = list(roi_preprocessors or [])
        self._roi_padding_px = max(0, roi_padding_px)
        self._roi_padding_x = None if roi_padding_x is None else max(0, roi_padding_x)
        self._roi_padding_y = None if roi_padding_y is None else max(0, roi_padding_y)
        self._overlay_label_mode = overlay_label_mode
        self._ocr_skip_stages = frozenset(ocr_skip_stages)

    def run(self, image: np.ndarray) -> PipelineResult:
        validate_image(image)
        started_at = perf_counter()
        artifacts: list[PipelineStageArtifact] = []

        preprocessed, ocr_source, source_transform = (
            self._apply_preprocessors_with_ocr_source(image, artifacts)
        )
        boxes = sort_boxes_reading_order(self._detector.detect(preprocessed))
        recognitions = self._recognize_boxes(ocr_source, boxes, artifacts)

        overlay = draw_ocr_overlay(
            preprocessed, recognitions, label_mode=self._overlay_label_mode
        )
        artifacts.append(
            PipelineStageArtifact(
                stage_name=f"detection:{self._detector.name}",
                image=overlay,
                metadata={"box_count": len(recognitions)},
            )
        )

        elapsed_ms = (perf_counter() - started_at) * 1000.0
        return PipelineResult(
            source_image=image,
            preprocessed_image=preprocessed,
            detections=recognitions,
            artifacts=artifacts,
            elapsed_ms=elapsed_ms,
            source_to_preprocessed=source_transform,
        )

    def _apply_preprocessors_with_ocr_source(
        self,
        image: np.ndarray,
        artifacts: list[PipelineStageArtifact],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if not self._ocr_skip_stages:
            preprocessed, transform = self._apply_preprocessors(
                image, self._preprocessors, "preprocess", artifacts
            )
            return preprocessed, preprocessed, transform

        current = image.copy()
        ocr_source = image.copy()
        transform: np.ndarray | None = None
        skipped_any = False
        for step in self._preprocessors:
            previous = current
            current, step_transform = step.process_with_transform(current)
            transform = compose_transforms(transform, step_transform)
            artifacts.append(
                build_preprocess_artifact(f"preprocess:{step.name}", previous, current)
            )
            if step.name in self._ocr_skip_stages:
                skipped_any = True
            elif skipped_any:
                ocr_source = step.process(ocr_source)
            else:
                ocr_source = current.copy()
        return current, ocr_source, transform

    def _apply_preprocessors(
        self,
        image: np.ndarray,
        steps: list[BasePreprocessor],
        prefix: str,
        artifacts: list[PipelineStageArtifact],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        current = image.copy()
        transform: np.ndarray | None = None
        for step in steps:
            previous = current
            current, step_transform = step.process_with_transform(current)
            transform = compose_transforms(transform, step_transform)
            artifacts.append(
                build_preprocess_artifact(f"{prefix}:{step.name}", previous, current)
            )
        return current, transform

    def _recognize_boxes(
        self,
        image: np.ndarray,
        boxes: list[BoundingBox],
        artifacts: list[PipelineStageArtifact],
    ) -> list[RecognizedText]:
        if len(boxes) >= 4 and self._recognizer.name.startswith("tesseract_"):
            worker_count = min(4, len(boxes))
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                outputs = list(
                    executor.map(
                        lambda item: self._recognize_single_box(
                            item[0], image, item[1]
                        ),
                        enumerate(boxes),
                    )
                )
        else:
            outputs = [
                self._recognize_single_box(index, image, box)
                for index, box in enumerate(boxes)
            ]

        results: list[RecognizedText] = []
        for recognition, roi_artifacts in outputs:
            artifacts.extend(roi_artifacts)
            if recognition is not None:
                results.append(recognition)
        return results

    def _recognize_single_box(
        self,
        index: int,
        image: np.ndarray,
        box: BoundingBox,
    ) -> tuple[RecognizedText | None, list[PipelineStageArtifact]]:
        roi = crop_bounding_box(
            image,
            box,
            padding=self._roi_padding_px,
            padding_x=self._roi_padding_x,
            padding_y=self._roi_padding_y,
        )
        if roi is None:
            return (None, [])
        roi_artifacts: list[PipelineStageArtifact] = []
        processed_roi, _ = self._apply_preprocessors(
            roi, self._roi_preprocessors, f"roi_{index}", roi_artifacts
        )
        text, confidence = self._recognizer.recognize(processed_roi)
        return (
            RecognizedText(box=box, text=text, confidence=confidence),
            roi_artifacts,
        )
