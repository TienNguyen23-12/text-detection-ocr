from typing import ClassVar

import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_float32, to_grayscale
from src.core.interfaces import BaseTextDetector
from src.core.models import BoundingBox


class ClassicalMorphologyTextDetector(BaseTextDetector):
    _EDGE_METHODS: ClassVar[frozenset[str]] = frozenset({"sobel", "canny"})

    def __init__(
        self,
        edge_method: str = "sobel",
        canny_low: int = 50,
        canny_high: int = 150,
        morph_kernel_size: tuple[int, int] = (15, 3),
        morph_iterations: int = 1,
        min_width: int = 12,
        min_height: int = 8,
        min_area: int = 120,
        max_area_ratio: float = 0.85,
        min_aspect_ratio: float = 0.5,
        max_aspect_ratio: float = 20.0,
        nms_threshold: float = 0.4,
    ) -> None:
        if edge_method not in self._EDGE_METHODS:
            raise ValueError(f"Unsupported edge_method: {edge_method}")
        if canny_low < 0 or canny_high <= canny_low:
            raise ValueError("Require 0 <= canny_low < canny_high")
        if morph_kernel_size[0] <= 0 or morph_kernel_size[1] <= 0:
            raise ValueError("morph_kernel_size dimensions must be > 0")
        if morph_iterations <= 0:
            raise ValueError("morph_iterations must be > 0")
        if min_width <= 0 or min_height <= 0 or min_area <= 0:
            raise ValueError("min_width, min_height, and min_area must be > 0")
        if not 0.0 < max_area_ratio <= 1.0:
            raise ValueError("max_area_ratio must be in (0.0, 1.0]")
        if min_aspect_ratio <= 0.0 or max_aspect_ratio <= min_aspect_ratio:
            raise ValueError("Require 0 < min_aspect_ratio < max_aspect_ratio")
        if not 0.0 <= nms_threshold <= 1.0:
            raise ValueError("nms_threshold must be in [0.0, 1.0]")

        self._edge_method = edge_method
        self._canny_low = canny_low
        self._canny_high = canny_high
        self._morph_kernel_size = morph_kernel_size
        self._morph_iterations = morph_iterations
        self._min_width = min_width
        self._min_height = min_height
        self._min_area = min_area
        self._max_area_ratio = max_area_ratio
        self._min_aspect_ratio = min_aspect_ratio
        self._max_aspect_ratio = max_aspect_ratio
        self._nms_threshold = nms_threshold

    @property
    def name(self) -> str:
        return f"classical_{self._edge_method}"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        gray = to_grayscale(image)
        if float(np.ptp(gray)) < 1e-6:
            return []

        edge_mask = self._extract_edge_mask(gray)
        closed_mask = self._apply_morphology(edge_mask)
        candidates = self._extract_candidate_boxes(closed_mask, edge_mask, gray.shape)
        if not candidates:
            return []

        filtered = self._apply_nms(candidates)
        return sorted(filtered, key=lambda box: (box.y_min, box.x_min))

    def _extract_edge_mask(self, gray: np.ndarray) -> np.ndarray:
        if self._edge_method == "canny":
            blurred = cv2.GaussianBlur(gray, (3, 3), 0.0, borderType=cv2.BORDER_REFLECT)
            return ensure_uint8(cv2.Canny(blurred, self._canny_low, self._canny_high))

        grad_x = cv2.Sobel(
            to_float32(gray),
            cv2.CV_32F,
            1,
            0,
            ksize=3,
            borderType=cv2.BORDER_REFLECT,
        )
        abs_grad = np.abs(grad_x)
        max_grad = float(np.max(abs_grad))
        if max_grad < 1e-6:
            return np.zeros_like(gray, dtype=np.uint8)
        scaled = ensure_uint8((abs_grad / max_grad) * 255.0)
        _, binary = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return ensure_uint8(binary)

    def _apply_morphology(self, edge_mask: np.ndarray) -> np.ndarray:
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, self._morph_kernel_size
        )
        closed = cv2.morphologyEx(
            edge_mask,
            cv2.MORPH_CLOSE,
            close_kernel,
            iterations=self._morph_iterations,
            borderType=cv2.BORDER_REPLICATE,
        )
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            open_kernel,
            iterations=1,
            borderType=cv2.BORDER_REPLICATE,
        )
        return ensure_uint8(cleaned)

    def _extract_candidate_boxes(
        self,
        closed_mask: np.ndarray,
        edge_mask: np.ndarray,
        image_shape: tuple[int, ...],
    ) -> list[BoundingBox]:
        height, width = image_shape[:2]
        max_area = float(height * width) * self._max_area_ratio
        contours, _ = cv2.findContours(
            closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes: list[BoundingBox] = []
        for contour in contours:
            x, y, box_w, box_h = cv2.boundingRect(contour)
            area = box_w * box_h
            aspect_ratio = box_w / float(max(1, box_h))
            if box_w < self._min_width or box_h < self._min_height:
                continue
            if area < self._min_area or float(area) > max_area:
                continue
            if not self._min_aspect_ratio <= aspect_ratio <= self._max_aspect_ratio:
                continue

            roi_edges = edge_mask[y : y + box_h, x : x + box_w]
            edge_density = float(np.count_nonzero(roi_edges)) / float(area)
            confidence = float(np.clip(edge_density * 3.0, 0.1, 1.0))
            boxes.append(
                BoundingBox(
                    x_min=int(x),
                    y_min=int(y),
                    x_max=int(min(width, x + box_w)),
                    y_max=int(min(height, y + box_h)),
                    confidence=confidence,
                )
            )
        return boxes

    def _apply_nms(self, candidates: list[BoundingBox]) -> list[BoundingBox]:
        if len(candidates) <= 1:
            return candidates

        rects = [[box.x_min, box.y_min, box.width, box.height] for box in candidates]
        scores = [box.confidence for box in candidates]
        indices = cv2.dnn.NMSBoxes(rects, scores, 0.0, self._nms_threshold)
        if len(indices) == 0:
            return []

        flat_indices = [int(idx) for idx in np.asarray(indices).reshape(-1)]
        return [candidates[idx] for idx in flat_indices]
