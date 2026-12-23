import cv2
import numpy as np

from src.core.image_utils import (
    ensure_uint8,
    to_grayscale,
    to_homogeneous,
    validate_image,
)
from src.core.interfaces import BasePreprocessor


class ResizeLongSidePreprocessor(BasePreprocessor):
    def __init__(self, max_long_side: int = 1200, min_long_side: int = 0) -> None:
        if max_long_side <= 0:
            raise ValueError(f"max_long_side must be > 0, got {max_long_side}")
        if not 0 <= min_long_side <= max_long_side:
            raise ValueError(
                f"Require 0 <= min_long_side <= max_long_side, got {min_long_side}"
            )
        self._max_long_side = max_long_side
        self._min_long_side = min_long_side

    @property
    def name(self) -> str:
        return "resize"

    def process(self, image: np.ndarray) -> np.ndarray:
        return self.process_with_transform(image)[0]

    def process_with_transform(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        validate_image(image)
        height, width = image.shape[:2]
        long_side = max(height, width)
        target_side = min(max(long_side, self._min_long_side), self._max_long_side)
        if target_side == long_side:
            return ensure_uint8(image).copy(), None

        scale = target_side / long_side
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        resized = cv2.resize(
            ensure_uint8(image),
            (new_width, new_height),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
        transform = np.diag([new_width / width, new_height / height, 1.0])
        return resized, transform


class DeskewPreprocessor(BasePreprocessor):
    def __init__(self, min_angle_deg: float = 0.5, max_angle_deg: float = 45.0) -> None:
        if min_angle_deg < 0.0 or max_angle_deg <= min_angle_deg:
            raise ValueError("Require 0 <= min_angle_deg < max_angle_deg")
        self._min_angle_deg = min_angle_deg
        self._max_angle_deg = max_angle_deg

    @property
    def name(self) -> str:
        return "deskew"

    def process(self, image: np.ndarray) -> np.ndarray:
        return self.process_with_transform(image)[0]

    def process_with_transform(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        validate_image(image)
        angle = self.estimate_skew_angle(image)
        if abs(angle) < self._min_angle_deg or abs(angle) > self._max_angle_deg:
            return ensure_uint8(image).copy(), None

        height, width = image.shape[:2]
        center = (width / 2.0, height / 2.0)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            ensure_uint8(image),
            rotation_matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return ensure_uint8(rotated), to_homogeneous(rotation_matrix)

    def estimate_skew_angle(self, image: np.ndarray) -> float:
        gray = to_grayscale(image)
        if float(np.ptp(gray)) < 1e-6:
            return 0.0

        line_angles = self._estimate_text_line_angles(gray)
        if line_angles:
            weights = np.array([weight for _, weight in line_angles], dtype=np.float64)
            angles = np.array([angle for angle, _ in line_angles], dtype=np.float64)
            return self._weighted_median(angles, weights)

        flag = (
            cv2.THRESH_BINARY_INV if float(np.mean(gray)) > 127.0 else cv2.THRESH_BINARY
        )
        _, binary = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)
        if coords is None or len(coords) < 10:
            return 0.0
        return self._normalize_rect_angle(cv2.minAreaRect(coords))

    def _estimate_text_line_angles(self, gray: np.ndarray) -> list[tuple[float, float]]:
        stroke_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        blackhat = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            stroke_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        tophat = cv2.morphologyEx(
            gray,
            cv2.MORPH_TOPHAT,
            stroke_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        stroke_map = cv2.max(blackhat, tophat)
        if float(np.max(stroke_map)) < 10.0:
            return []

        _, binary = cv2.threshold(
            stroke_map, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            close_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            open_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        height, width = gray.shape[:2]
        max_region_area = float(height * width) * 0.4
        angles: list[tuple[float, float]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 80.0 or area > max_region_area:
                continue
            rect = cv2.minAreaRect(contour)
            box_w, box_h = rect[1]
            long_side = max(box_w, box_h)
            short_side = max(1.0, min(box_w, box_h))
            if long_side < 20.0 or (long_side / short_side) < 2.0:
                continue
            angle = self._normalize_rect_angle(rect)
            if abs(angle) <= self._max_angle_deg:
                angles.append((angle, long_side))
        return angles

    def _normalize_rect_angle(
        self, rect: tuple[tuple[float, float], tuple[float, float], float]
    ) -> float:
        box_width, box_height = rect[1]
        raw_angle = float(rect[2])
        if box_width < box_height:
            raw_angle += 90.0
        if raw_angle > 45.0:
            raw_angle -= 90.0
        if raw_angle < -45.0:
            raw_angle += 90.0
        return raw_angle

    def _weighted_median(self, values: np.ndarray, weights: np.ndarray) -> float:
        order = np.argsort(values)
        sorted_vals = values[order]
        sorted_weights = weights[order]
        cumulative = np.cumsum(sorted_weights)
        cutoff = 0.5 * float(sorted_weights.sum())
        idx = int(np.searchsorted(cumulative, cutoff))
        idx = min(max(idx, 0), len(sorted_vals) - 1)
        return float(sorted_vals[idx])
