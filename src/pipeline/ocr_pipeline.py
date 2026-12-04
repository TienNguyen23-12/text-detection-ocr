from time import perf_counter

import numpy as np

from src.core.image_utils import (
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
    ) -> None:
        self._preprocessors = list(preprocessors)
        self._detector = detector
        self._recognizer = recognizer
        self._roi_preprocessors = list(roi_preprocessors or [])
        self._roi_padding_px = max(0, roi_padding_px)
        self._roi_padding_x = None if roi_padding_x is None else max(0, roi_padding_x)
        self._roi_padding_y = None if roi_padding_y is None else max(0, roi_padding_y)
        self._overlay_label_mode = overlay_label_mode

    def run(self, image: np.ndarray) -> PipelineResult:
        validate_image(image)
        started_at = perf_counter()
        artifacts: list[PipelineStageArtifact] = []

        preprocessed = self._apply_preprocessors(
            image, self._preprocessors, "preprocess", artifacts
        )
        boxes = sort_boxes_reading_order(self._detector.detect(preprocessed))
        recognitions = self._recognize_boxes(preprocessed, boxes, artifacts)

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
        )

    def _apply_preprocessors(
        self,
        image: np.ndarray,
        steps: list[BasePreprocessor],
        prefix: str,
        artifacts: list[PipelineStageArtifact],
    ) -> np.ndarray:
        current = image.copy()
        for step in steps:
            current = step.process(current)
            artifacts.append(
                PipelineStageArtifact(
                    stage_name=f"{prefix}:{step.name}",
                    image=current.copy(),
                )
            )
        return current

    def _recognize_boxes(
        self,
        image: np.ndarray,
        boxes: list[BoundingBox],
        artifacts: list[PipelineStageArtifact],
    ) -> list[RecognizedText]:
        results: list[RecognizedText] = []
        for index, box in enumerate(boxes):
            roi = crop_bounding_box(
                image,
                box,
                padding=self._roi_padding_px,
                padding_x=self._roi_padding_x,
                padding_y=self._roi_padding_y,
            )
            if roi is None:
                continue
            processed_roi = self._apply_preprocessors(
                roi, self._roi_preprocessors, f"roi_{index}", artifacts
            )
            text, confidence = self._recognizer.recognize(processed_roi)
            results.append(RecognizedText(box=box, text=text, confidence=confidence))
        return results
