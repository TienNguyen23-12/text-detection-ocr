from typing import ClassVar

import cv2
import numpy as np

from src.core.image_utils import (
    ensure_uint8,
    sort_boxes_reading_order,
    to_float32,
    to_grayscale,
)
from src.core.interfaces import BaseTextDetector
from src.core.models import BoundingBox


class ClassicalMorphologyTextDetector(BaseTextDetector):
    _EDGE_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"sobel", "canny", "tophat_sobel", "sobel_stretched", "blackhat_sobel"}
    )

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
        suppress_border_lines: bool = False,
        open_kernel_size: tuple[int, int] = (3, 3),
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
        if open_kernel_size[0] <= 0 or open_kernel_size[1] <= 0:
            raise ValueError("open_kernel_size dimensions must be > 0")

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
        self._suppress_border_lines = suppress_border_lines
        self._open_kernel_size = open_kernel_size

    @property
    def name(self) -> str:
        return f"classical_{self._edge_method}"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        gray = to_grayscale(image)
        if float(np.ptp(gray)) < 1e-6:
            return []

        edge_mask = self._extract_edge_mask(gray)
        if self._suppress_border_lines:
            edge_mask = self._remove_border_lines(edge_mask)
        closed_mask = self._apply_morphology(edge_mask)
        candidates = self._extract_candidate_boxes(closed_mask, edge_mask, gray.shape)
        if not candidates:
            return []

        filtered = self._apply_nms(candidates)
        return sort_boxes_reading_order(filtered)

    def _extract_edge_mask(self, gray: np.ndarray) -> np.ndarray:
        if self._edge_method == "canny":
            blurred = cv2.GaussianBlur(gray, (3, 3), 0.0, borderType=cv2.BORDER_REFLECT)
            return ensure_uint8(cv2.Canny(blurred, self._canny_low, self._canny_high))

        if self._edge_method == "sobel_stretched":
            return self._extract_sobel_stretched_mask(gray)

        if self._edge_method == "blackhat_sobel":
            sobel_mask = self._extract_sobel_stretched_mask(gray)
            hat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
            black_tophat = cv2.morphologyEx(
                gray,
                cv2.MORPH_BLACKHAT,
                hat_kernel,
                borderType=cv2.BORDER_REPLICATE,
            )
            black_mask = self._threshold_hat_response(black_tophat, min_threshold=24.0)
            return ensure_uint8(cv2.bitwise_or(sobel_mask, black_mask))

        sobel_mask = self._extract_sobel_mask(gray)
        if self._edge_method == "sobel":
            return sobel_mask

        hat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
        white_tophat = cv2.morphologyEx(
            gray,
            cv2.MORPH_TOPHAT,
            hat_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        black_tophat = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            hat_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        white_mask = self._threshold_hat_response(white_tophat, min_threshold=24.0)
        black_mask = self._threshold_hat_response(black_tophat, min_threshold=24.0)
        combined = cv2.bitwise_or(sobel_mask, cv2.bitwise_or(white_mask, black_mask))
        return ensure_uint8(combined)

    def _extract_sobel_mask(self, gray: np.ndarray) -> np.ndarray:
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

    def _extract_sobel_stretched_mask(
        self,
        gray: np.ndarray,
        percentile: float = 99.0,
        min_threshold: float = 35.0,
    ) -> np.ndarray:
        grad_x = cv2.Sobel(
            to_float32(gray),
            cv2.CV_32F,
            1,
            0,
            ksize=3,
            borderType=cv2.BORDER_REFLECT,
        )
        abs_grad = np.abs(grad_x)
        scale_ref = float(np.percentile(abs_grad, percentile))
        if scale_ref < 1e-6:
            return np.zeros_like(gray, dtype=np.uint8)
        scaled = ensure_uint8(np.clip((abs_grad / scale_ref) * 255.0, 0.0, 255.0))
        otsu_threshold, _ = cv2.threshold(
            scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        effective_threshold = max(float(otsu_threshold), min_threshold)
        _, binary = cv2.threshold(scaled, effective_threshold, 255, cv2.THRESH_BINARY)
        return ensure_uint8(binary)

    def _threshold_hat_response(
        self,
        response: np.ndarray,
        min_threshold: float,
    ) -> np.ndarray:
        if float(np.max(response)) < min_threshold:
            return np.zeros_like(response, dtype=np.uint8)
        otsu_threshold, _ = cv2.threshold(
            response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        effective_threshold = max(float(otsu_threshold), min_threshold)
        _, binary = cv2.threshold(response, effective_threshold, 255, cv2.THRESH_BINARY)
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
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self._open_kernel_size)
        cleaned = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            open_kernel,
            iterations=1,
            borderType=cv2.BORDER_REPLICATE,
        )
        return ensure_uint8(cleaned)

    def _remove_border_lines(self, edge_mask: np.ndarray) -> np.ndarray:
        height, width = edge_mask.shape[:2]
        vertical_len = max(36, height // 14)
        horizontal_len = max(80, width // 8)

        thick_horizontal_blocks = cv2.morphologyEx(
            edge_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)),
            borderType=cv2.BORDER_REPLICATE,
        )
        thin_vertical_candidates = cv2.subtract(edge_mask, thick_horizontal_blocks)
        vertical_dilated = cv2.dilate(
            thin_vertical_candidates,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)),
            borderType=cv2.BORDER_REPLICATE,
        )
        vertical_lines = cv2.morphologyEx(
            vertical_dilated,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_len)),
            borderType=cv2.BORDER_REPLICATE,
        )
        vertical_lines = cv2.dilate(
            vertical_lines,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)),
            borderType=cv2.BORDER_REPLICATE,
        )

        thick_vertical_blocks = cv2.morphologyEx(
            edge_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)),
            borderType=cv2.BORDER_REPLICATE,
        )
        thin_horizontal_candidates = cv2.subtract(edge_mask, thick_vertical_blocks)
        horizontal_dilated = cv2.dilate(
            thin_horizontal_candidates,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)),
            borderType=cv2.BORDER_REPLICATE,
        )
        horizontal_lines = cv2.morphologyEx(
            horizontal_dilated,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_len, 1)),
            borderType=cv2.BORDER_REPLICATE,
        )
        horizontal_lines = cv2.dilate(
            horizontal_lines,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)),
            borderType=cv2.BORDER_REPLICATE,
        )
        lines = cv2.bitwise_or(vertical_lines, horizontal_lines)
        return ensure_uint8(cv2.subtract(edge_mask, lines))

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
