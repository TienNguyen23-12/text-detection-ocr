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
from src.preprocessing.binarization import compute_isodata_threshold


class ClassicalMorphologyTextDetector(BaseTextDetector):
    _EDGE_METHODS: ClassVar[frozenset[str]] = frozenset(
        {
            "sobel",
            "canny",
            "tophat_sobel",
            "sobel_stretched",
            "blackhat_sobel",
            "horizontal_hat_sobel",
            "morph_gradient",
        }
    )
    _THRESHOLD_METHODS: ClassVar[frozenset[str]] = frozenset({"otsu", "isodata"})
    _MAX_ENLARGEMENT: ClassVar[float] = 3.0
    _MIN_LETTER_SAMPLES: ClassVar[int] = 10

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
        reference_long_side: int = 1200,
        min_letter_height: int = 0,
        threshold_method: str = "otsu",
    ) -> None:
        if edge_method not in self._EDGE_METHODS:
            raise ValueError(f"Unsupported edge_method: {edge_method}")
        if threshold_method not in self._THRESHOLD_METHODS:
            raise ValueError(f"Unsupported threshold_method: {threshold_method}")
        if edge_method == "canny" and threshold_method != "otsu":
            raise ValueError("canny uses its own hysteresis thresholds")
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
        if reference_long_side <= 0:
            raise ValueError("reference_long_side must be > 0")
        if min_letter_height < 0:
            raise ValueError("min_letter_height must be >= 0")

        self._edge_method = edge_method
        self._threshold_method = threshold_method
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
        self._reference_long_side = reference_long_side
        self._min_letter_height = min_letter_height

    @property
    def name(self) -> str:
        if self._threshold_method == "otsu":
            return f"classical_{self._edge_method}"
        return f"classical_{self._edge_method}_{self._threshold_method}"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        gray = to_grayscale(image)
        if float(np.ptp(gray)) < 1e-6:
            return []

        working_gray = self._resize_to_working_frame(gray)
        working_boxes = self._detect_in_working_frame(working_gray)
        source_boxes = self._rescale_boxes(
            working_boxes, working_gray.shape, gray.shape
        )
        return sort_boxes_reading_order(source_boxes)

    def _resize_to_working_frame(self, gray: np.ndarray) -> np.ndarray:
        scale = self._reference_long_side / max(gray.shape[:2])
        if scale < 1.0:
            return cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        if scale == 1.0 or not self._has_tiny_letters(gray):
            return gray
        scale = min(scale, self._MAX_ENLARGEMENT)
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def _has_tiny_letters(self, gray: np.ndarray) -> bool:
        if self._min_letter_height == 0:
            return False
        letter_height = self._estimate_letter_height(gray)
        return 0.0 < letter_height < self._min_letter_height

    def _estimate_letter_height(self, gray: np.ndarray) -> float:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
        responses = [
            cv2.morphologyEx(gray, operation, kernel, borderType=cv2.BORDER_REPLICATE)
            for operation in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT)
        ]
        strokes = max(
            responses, key=lambda response: float(np.percentile(response, 98.0))
        )
        _, stroke_mask = cv2.threshold(
            strokes, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(stroke_mask)
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        is_letter = (
            (heights >= 3)
            & (heights <= gray.shape[0] * 0.25)
            & (widths >= 2)
            & (widths <= 3 * heights)
        )
        if np.count_nonzero(is_letter) < self._MIN_LETTER_SAMPLES:
            return 0.0
        return float(np.median(heights[is_letter]))

    def _rescale_boxes(
        self,
        boxes: list[BoundingBox],
        working_shape: tuple[int, ...],
        source_shape: tuple[int, ...],
    ) -> list[BoundingBox]:
        if working_shape == source_shape:
            return boxes
        scale_y = source_shape[0] / working_shape[0]
        scale_x = source_shape[1] / working_shape[1]
        return [
            BoundingBox(
                x_min=int(round(box.x_min * scale_x)),
                y_min=int(round(box.y_min * scale_y)),
                x_max=min(source_shape[1], int(round(box.x_max * scale_x))),
                y_max=min(source_shape[0], int(round(box.y_max * scale_y))),
                confidence=box.confidence,
            )
            for box in boxes
        ]

    def _detect_in_working_frame(self, gray: np.ndarray) -> list[BoundingBox]:
        edge_mask = self._extract_edge_mask(gray)
        if self._suppress_border_lines:
            edge_mask = self._remove_border_lines(edge_mask)
        closed_mask = self._apply_morphology(edge_mask)
        candidates = self._extract_candidate_boxes(closed_mask, edge_mask, gray.shape)
        if not candidates:
            return []

        filtered = self._apply_nms(candidates)
        if self._suppress_border_lines:
            filtered = self._filter_tiny_fragments(filtered)
        return filtered

    def _filter_tiny_fragments(self, boxes: list[BoundingBox]) -> list[BoundingBox]:
        if len(boxes) < 8:
            return boxes
        heights = sorted(box.height for box in boxes)
        median_h = float(heights[len(heights) // 2])
        if median_h < 16.0:
            return boxes
        min_full_h = 0.48 * median_h
        min_narrow_h = 0.60 * median_h
        min_narrow_w = 1.2 * median_h
        kept = [
            box
            for box in boxes
            if not (
                box.height < min_full_h
                or (box.height < min_narrow_h and box.width < min_narrow_w)
            )
        ]
        return kept if kept else boxes

    def _extract_edge_mask(self, gray: np.ndarray) -> np.ndarray:
        if self._edge_method == "canny":
            blurred = cv2.GaussianBlur(gray, (3, 3), 0.0, borderType=cv2.BORDER_REFLECT)
            return ensure_uint8(cv2.Canny(blurred, self._canny_low, self._canny_high))

        if self._edge_method == "morph_gradient":
            return self._extract_morph_gradient_mask(gray)

        if self._edge_method == "sobel_stretched":
            return self._extract_sobel_stretched_mask(gray)

        if self._edge_method == "blackhat_sobel":
            return self._extract_hat_sobel_mask(
                gray, hat_size=(17, 17), hat_operations=(cv2.MORPH_BLACKHAT,)
            )

        if self._edge_method == "horizontal_hat_sobel":
            return self._extract_hat_sobel_mask(
                gray,
                hat_size=(17, 1),
                hat_operations=(cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT),
            )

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

    def _extract_hat_sobel_mask(
        self,
        gray: np.ndarray,
        hat_size: tuple[int, int],
        hat_operations: tuple[int, ...],
    ) -> np.ndarray:
        smoothed = cv2.GaussianBlur(
            gray,
            (3, 3),
            sigmaX=0.75,
            sigmaY=0.75,
            borderType=cv2.BORDER_REFLECT,
        )
        sobel_mask = self._extract_sobel_stretched_mask(smoothed, min_raw_grad=20.0)
        hat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, hat_size)
        hat_response = np.maximum.reduce(
            [
                cv2.morphologyEx(
                    smoothed, operation, hat_kernel, borderType=cv2.BORDER_REPLICATE
                )
                for operation in hat_operations
            ]
        )
        global_mask = self._threshold_hat_response(hat_response, min_threshold=22.0)
        local_mask = self._threshold_hat_local(
            hat_response, min_signal=16.0, offset_c=-14.0
        )
        hat_mask = cv2.bitwise_or(global_mask, local_mask)
        return ensure_uint8(cv2.bitwise_or(sobel_mask, hat_mask))

    def _extract_sobel_mask(self, gray: np.ndarray) -> np.ndarray:
        grad_x = cv2.Sobel(
            to_float32(gray),
            cv2.CV_32F,
            1,
            0,
            ksize=3,
            borderType=cv2.BORDER_REFLECT,
        )
        return self._binarize_gradient(np.abs(grad_x))

    def _extract_morph_gradient_mask(self, gray: np.ndarray) -> np.ndarray:
        gradient = cv2.morphologyEx(
            gray,
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            borderType=cv2.BORDER_REPLICATE,
        )
        return self._binarize_gradient(to_float32(gradient))

    def _binarize_gradient(self, magnitude: np.ndarray) -> np.ndarray:
        max_magnitude = float(np.max(magnitude))
        if max_magnitude < 1e-6:
            return np.zeros_like(magnitude, dtype=np.uint8)
        scaled = ensure_uint8((magnitude / max_magnitude) * 255.0)
        threshold = self._compute_global_threshold(scaled)
        _, binary = cv2.threshold(scaled, threshold, 255, cv2.THRESH_BINARY)
        return ensure_uint8(binary)

    def _compute_global_threshold(self, response: np.ndarray) -> float:
        if self._threshold_method == "isodata":
            return compute_isodata_threshold(response)
        otsu_threshold, _ = cv2.threshold(
            response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        return float(otsu_threshold)

    def _extract_sobel_stretched_mask(
        self,
        gray: np.ndarray,
        percentile: float = 99.0,
        min_threshold: float = 35.0,
        min_raw_grad: float = 0.0,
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
        effective_threshold = max(self._compute_global_threshold(scaled), min_threshold)
        _, binary = cv2.threshold(scaled, effective_threshold, 255, cv2.THRESH_BINARY)
        if min_raw_grad > 0.0:
            raw_floor = (abs_grad >= min_raw_grad).astype(np.uint8) * 255
            binary = cv2.bitwise_and(ensure_uint8(binary), raw_floor)
        return ensure_uint8(binary)

    def _threshold_hat_response(
        self,
        response: np.ndarray,
        min_threshold: float,
    ) -> np.ndarray:
        if float(np.max(response)) < min_threshold:
            return np.zeros_like(response, dtype=np.uint8)
        effective_threshold = max(
            self._compute_global_threshold(response), min_threshold
        )
        _, binary = cv2.threshold(response, effective_threshold, 255, cv2.THRESH_BINARY)
        return ensure_uint8(binary)

    def _threshold_hat_local(
        self,
        response: np.ndarray,
        min_signal: float = 16.0,
        block_size: int = 31,
        offset_c: float = -8.0,
    ) -> np.ndarray:
        if float(np.max(response)) < min_signal:
            return np.zeros_like(response, dtype=np.uint8)
        adaptive = cv2.adaptiveThreshold(
            response,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            block_size,
            offset_c,
        )
        signal_floor = (response.astype(np.float32) >= min_signal).astype(
            np.uint8
        ) * 255
        return ensure_uint8(cv2.bitwise_and(adaptive, signal_floor))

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
            if self._suppress_border_lines:
                touches_side_edge = x <= 2 or (x + box_w) >= (width - 2)
                if (
                    touches_side_edge
                    and aspect_ratio < 0.45
                    and box_h >= max(40, height // 18)
                ):
                    continue
                if box_h >= max(34, self._min_height * 3) and box_w >= max(
                    32, self._min_width * 2
                ):
                    split_boxes = self._split_vertically_merged_box(
                        x=x,
                        y=y,
                        box_w=box_w,
                        box_h=box_h,
                        edge_mask=edge_mask,
                        image_width=width,
                        max_area=max_area,
                    )
                    if split_boxes is not None:
                        boxes.extend(split_boxes)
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

    def _split_vertically_merged_box(
        self,
        x: int,
        y: int,
        box_w: int,
        box_h: int,
        edge_mask: np.ndarray,
        image_width: int,
        max_area: float,
    ) -> list[BoundingBox] | None:
        roi_edges = edge_mask[y : y + box_h, x : x + box_w]
        col_spans = self._find_column_spans(roi_edges, box_w, box_h)
        split_boxes: list[BoundingBox] = []
        for col_start, col_end in col_spans:
            sub_edges = roi_edges[:, col_start:col_end]
            row_boxes = self._split_region_by_rows(
                offset_x=x + col_start,
                offset_y=y,
                region_edges=sub_edges,
                full_edge_mask=edge_mask,
                image_width=image_width,
                max_area=max_area,
            )
            if row_boxes is not None:
                split_boxes.extend(row_boxes)
                continue
            single_box = self._tighten_region_box(
                offset_x=x + col_start,
                offset_y=y,
                region_edges=sub_edges,
                full_edge_mask=edge_mask,
                image_width=image_width,
                max_area=max_area,
            )
            if single_box is not None:
                split_boxes.append(single_box)

        if len(split_boxes) < 2:
            return None
        return split_boxes

    def _find_column_spans(
        self,
        roi_edges: np.ndarray,
        box_w: int,
        box_h: int,
    ) -> list[tuple[int, int]]:
        if box_w < 80 or box_h < 36:
            return [(0, box_w)]
        col_counts = np.count_nonzero(roi_edges, axis=0).astype(np.float32)
        col_peak = float(np.max(col_counts))
        if col_peak < 3.0:
            return [(0, box_w)]
        col_threshold = max(1.0, col_peak * 0.06)
        min_col_gap = max(12, box_h // 3)
        spans = self._extract_active_spans(col_counts, col_threshold, min_col_gap)
        valid = [(s, e) for s, e in spans if (e - s) >= self._min_width]
        return valid if len(valid) >= 2 else [(0, box_w)]

    def _split_region_by_rows(
        self,
        offset_x: int,
        offset_y: int,
        region_edges: np.ndarray,
        full_edge_mask: np.ndarray,
        image_width: int,
        max_area: float,
    ) -> list[BoundingBox] | None:
        region_h, _ = region_edges.shape
        row_counts = np.count_nonzero(region_edges, axis=1).astype(np.float32)
        peak = float(np.max(row_counts))
        if peak < 3.0:
            return None
        min_row = float(np.percentile(row_counts, 10.0))
        active_threshold = max(
            1.0, min(peak * 0.34, min_row + (0.28 * max(0.0, peak - min_row)))
        )
        min_gap_rows = max(2, region_h // 40)
        merged_spans = self._extract_active_spans(
            row_counts, active_threshold, min_gap_rows
        )
        if len(merged_spans) < 2:
            return None

        sub_boxes: list[BoundingBox] = []
        min_band_peak = max(3.0, min(peak * 0.15, float(self._min_width)))
        for band_start, band_end in merged_spans:
            band_h = band_end - band_start
            if band_h < self._min_height:
                continue
            if float(np.max(row_counts[band_start:band_end])) < min_band_peak:
                continue
            box = self._tighten_region_box(
                offset_x=offset_x,
                offset_y=offset_y + band_start,
                region_edges=region_edges[band_start:band_end, :],
                full_edge_mask=full_edge_mask,
                image_width=image_width,
                max_area=max_area,
            )
            if box is not None:
                sub_boxes.append(box)

        return sub_boxes if len(sub_boxes) >= 2 else None

    def _extract_active_spans(
        self,
        profile: np.ndarray,
        threshold: float,
        min_gap: int,
    ) -> list[tuple[int, int]]:
        raw_spans: list[tuple[int, int]] = []
        in_span = False
        span_start = 0
        for idx, count in enumerate(profile):
            if count > threshold:
                if not in_span:
                    span_start = idx
                    in_span = True
            elif in_span:
                raw_spans.append((span_start, idx))
                in_span = False
        if in_span:
            raw_spans.append((span_start, len(profile)))
        if len(raw_spans) <= 1:
            return raw_spans
        merged: list[tuple[int, int]] = [raw_spans[0]]
        for next_start, next_end in raw_spans[1:]:
            prev_start, prev_end = merged[-1]
            if (next_start - prev_end) < min_gap:
                merged[-1] = (prev_start, next_end)
            else:
                merged.append((next_start, next_end))
        return merged

    def _tighten_region_box(
        self,
        offset_x: int,
        offset_y: int,
        region_edges: np.ndarray,
        full_edge_mask: np.ndarray,
        image_width: int,
        max_area: float,
    ) -> BoundingBox | None:
        active_rows = np.flatnonzero(np.any(region_edges > 0, axis=1))
        active_cols = np.flatnonzero(np.any(region_edges > 0, axis=0))
        if active_rows.size == 0 or active_cols.size == 0:
            return None
        sub_y1 = offset_y + int(active_rows[0])
        sub_y2 = offset_y + int(active_rows[-1]) + 1
        sub_x1 = offset_x + int(active_cols[0])
        sub_x2 = min(image_width, offset_x + int(active_cols[-1]) + 1)
        sub_w = sub_x2 - sub_x1
        sub_h = sub_y2 - sub_y1
        sub_area = sub_w * sub_h
        sub_aspect = sub_w / float(max(1, sub_h))
        if sub_w < self._min_width or sub_h < self._min_height:
            return None
        if sub_area < self._min_area or float(sub_area) > max_area:
            return None
        if not self._min_aspect_ratio <= sub_aspect <= self._max_aspect_ratio:
            return None
        sub_edges = full_edge_mask[sub_y1:sub_y2, sub_x1:sub_x2]
        edge_density = float(np.count_nonzero(sub_edges)) / float(sub_area)
        confidence = float(np.clip(edge_density * 3.0, 0.1, 1.0))
        return BoundingBox(
            x_min=sub_x1,
            y_min=sub_y1,
            x_max=sub_x2,
            y_max=sub_y2,
            confidence=confidence,
        )

    def _apply_nms(self, candidates: list[BoundingBox]) -> list[BoundingBox]:
        if len(candidates) <= 1:
            return candidates

        merged = self._merge_same_line_overlapping_boxes(candidates)
        if len(merged) <= 1:
            return merged

        rects = [[box.x_min, box.y_min, box.width, box.height] for box in merged]
        scores = [box.confidence for box in merged]
        indices = cv2.dnn.NMSBoxes(rects, scores, 0.0, self._nms_threshold)
        if len(indices) == 0:
            return []

        flat_indices = [int(idx) for idx in np.asarray(indices).reshape(-1)]
        return [merged[idx] for idx in flat_indices]

    def _merge_same_line_overlapping_boxes(
        self,
        candidates: list[BoundingBox],
        containment_threshold: float = 0.45,
        vertical_overlap_threshold: float = 0.5,
        max_height_ratio: float = 1.8,
    ) -> list[BoundingBox]:
        current = sorted(
            candidates,
            key=lambda box: (box.area, box.confidence),
            reverse=True,
        )
        changed = True
        while changed and len(current) > 1:
            changed = False
            next_boxes: list[BoundingBox] = []
            for box in current:
                merged_idx = self._find_merge_target(
                    box=box,
                    pool=next_boxes,
                    containment_threshold=containment_threshold,
                    vertical_overlap_threshold=vertical_overlap_threshold,
                    max_height_ratio=max_height_ratio,
                )
                if merged_idx is None:
                    next_boxes.append(box)
                    continue
                target = next_boxes[merged_idx]
                next_boxes[merged_idx] = BoundingBox(
                    x_min=min(target.x_min, box.x_min),
                    y_min=min(target.y_min, box.y_min),
                    x_max=max(target.x_max, box.x_max),
                    y_max=max(target.y_max, box.y_max),
                    confidence=max(target.confidence, box.confidence),
                )
                changed = True
            current = sorted(
                next_boxes,
                key=lambda box: (box.area, box.confidence),
                reverse=True,
            )
        return current

    def _find_merge_target(
        self,
        box: BoundingBox,
        pool: list[BoundingBox],
        containment_threshold: float,
        vertical_overlap_threshold: float,
        max_height_ratio: float,
    ) -> int | None:
        for idx, target in enumerate(pool):
            inter_x = max(
                0, min(box.x_max, target.x_max) - max(box.x_min, target.x_min)
            )
            if inter_x <= 0:
                continue
            inter_y = max(
                0, min(box.y_max, target.y_max) - max(box.y_min, target.y_min)
            )
            if inter_y <= 0:
                continue
            min_h = max(1, min(box.height, target.height))
            max_h = max(box.height, target.height)
            min_w = max(1, min(box.width, target.width))
            inter_area = inter_x * inter_y
            min_area = max(1, min(box.area, target.area))
            containment = inter_area / float(min_area)
            if containment >= 0.65 and max_h <= 64:
                return idx
            if (max_h / float(min_h)) > max_height_ratio:
                continue
            if (inter_y / float(min_h)) < vertical_overlap_threshold:
                continue
            if containment >= containment_threshold:
                return idx
            if (inter_x / float(min_w)) >= 0.25 and (inter_y / float(min_h)) >= 0.60:
                return idx
        return None


def build_text_proposal_detector(
    min_letter_height: int = 10,
) -> ClassicalMorphologyTextDetector:
    return ClassicalMorphologyTextDetector(
        edge_method="horizontal_hat_sobel",
        morph_kernel_size=(15, 1),
        open_kernel_size=(2, 2),
        min_width=5,
        min_height=8,
        min_area=45,
        max_area_ratio=0.35,
        min_aspect_ratio=0.18,
        max_aspect_ratio=40.0,
        suppress_border_lines=True,
        min_letter_height=min_letter_height,
    )
