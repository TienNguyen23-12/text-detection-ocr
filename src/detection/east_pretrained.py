from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np

from src.core.image_utils import ensure_bgr, sort_boxes_reading_order
from src.core.interfaces import BaseTextDetector
from src.core.models import BoundingBox


class OpenCVEastTextDetector(BaseTextDetector):
    _OUTPUT_LAYERS: ClassVar[tuple[str, str]] = (
        "feature_fusion/Conv_7/Sigmoid",
        "feature_fusion/concat_3",
    )
    _MEAN_BGR: ClassVar[tuple[float, float, float]] = (123.68, 116.78, 103.94)

    def __init__(
        self,
        model_path: str | Path,
        input_width: int = 320,
        input_height: int = 320,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        net: Any | None = None,
    ) -> None:
        if input_width <= 0 or input_width % 32 != 0:
            raise ValueError("input_width must be a positive multiple of 32")
        if input_height <= 0 or input_height % 32 != 0:
            raise ValueError("input_height must be a positive multiple of 32")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.0, 1.0]")
        if not 0.0 <= nms_threshold <= 1.0:
            raise ValueError("nms_threshold must be in [0.0, 1.0]")

        self._model_path = Path(model_path)
        self._input_width = input_width
        self._input_height = input_height
        self._confidence_threshold = confidence_threshold
        self._nms_threshold = nms_threshold

        if net is not None:
            self._net = net
        else:
            if not self._model_path.is_file():
                raise FileNotFoundError(
                    f"EAST model file not found: {self._model_path}"
                )
            self._net = cv2.dnn.readNet(str(self._model_path))

    @property
    def name(self) -> str:
        return "opencv_east"

    def with_input_size(self, input_size: int) -> "OpenCVEastTextDetector":
        return OpenCVEastTextDetector(
            model_path=self._model_path,
            input_width=input_size,
            input_height=input_size,
            confidence_threshold=self._confidence_threshold,
            nms_threshold=self._nms_threshold,
            net=self._net,
        )

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        bgr = ensure_bgr(image)
        orig_height, orig_width = bgr.shape[:2]
        ratio_x = orig_width / float(self._input_width)
        ratio_y = orig_height / float(self._input_height)

        blob = cv2.dnn.blobFromImage(
            bgr,
            1.0,
            (self._input_width, self._input_height),
            self._MEAN_BGR,
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob)
        scores, geometry = self._net.forward(list(self._OUTPUT_LAYERS))

        rects, confidences = self._decode_predictions(scores, geometry)
        if not rects:
            return []

        indices = cv2.dnn.NMSBoxes(
            rects, confidences, self._confidence_threshold, self._nms_threshold
        )
        if len(indices) == 0:
            return []

        boxes: list[BoundingBox] = []
        for idx in np.asarray(indices).reshape(-1):
            x, y, box_w, box_h = rects[int(idx)]
            x_min = max(0, int(round(x * ratio_x)))
            y_min = max(0, int(round(y * ratio_y)))
            x_max = min(orig_width, int(round((x + box_w) * ratio_x)))
            y_max = min(orig_height, int(round((y + box_h) * ratio_y)))
            if x_max <= x_min or y_max <= y_min:
                continue
            boxes.append(
                BoundingBox(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                    confidence=float(np.clip(confidences[int(idx)], 0.0, 1.0)),
                )
            )
        return sort_boxes_reading_order(boxes)

    def _decode_predictions(
        self,
        scores: np.ndarray,
        geometry: np.ndarray,
    ) -> tuple[list[list[int]], list[float]]:
        num_rows, num_cols = scores.shape[2:4]
        rects: list[list[int]] = []
        confidences: list[float] = []

        for row in range(num_rows):
            row_scores = scores[0, 0, row]
            top_data = geometry[0, 0, row]
            right_data = geometry[0, 1, row]
            bottom_data = geometry[0, 2, row]
            left_data = geometry[0, 3, row]
            angles_data = geometry[0, 4, row]

            for col in range(num_cols):
                score = float(row_scores[col])
                if score < self._confidence_threshold:
                    continue

                offset_x = col * 4.0
                offset_y = row * 4.0
                angle = float(angles_data[col])
                cos_a = float(np.cos(angle))
                sin_a = float(np.sin(angle))

                box_height = float(top_data[col] + bottom_data[col])
                box_width = float(right_data[col] + left_data[col])
                if box_width <= 0.0 or box_height <= 0.0:
                    continue

                end_x = (
                    offset_x
                    + (cos_a * float(right_data[col]))
                    + (sin_a * float(bottom_data[col]))
                )
                end_y = (
                    offset_y
                    - (sin_a * float(right_data[col]))
                    + (cos_a * float(bottom_data[col]))
                )
                start_x = int(round(end_x - box_width))
                start_y = int(round(end_y - box_height))

                rects.append(
                    [start_x, start_y, int(round(box_width)), int(round(box_height))]
                )
                confidences.append(score)

        return rects, confidences
