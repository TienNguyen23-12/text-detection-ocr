from typing import ClassVar

import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_grayscale
from src.core.interfaces import BasePreprocessor


def iterate_isodata_threshold(
    histogram: np.ndarray,
    initial_threshold: float,
    tolerance: float = 0.01,
    max_iterations: int = 256,
) -> float:
    counts = np.asarray(histogram, dtype=np.float64).ravel()
    if counts.sum() <= 0.0:
        raise ValueError("histogram must contain at least one pixel")
    levels = np.arange(counts.size, dtype=np.float64)
    threshold = float(initial_threshold)
    for _ in range(max_iterations):
        is_low = levels <= threshold
        low_weight = counts[is_low].sum()
        high_weight = counts[~is_low].sum()
        if low_weight <= 0.0 or high_weight <= 0.0:
            return threshold
        low_mean = (levels[is_low] * counts[is_low]).sum() / low_weight
        high_mean = (levels[~is_low] * counts[~is_low]).sum() / high_weight
        updated = float((low_mean + high_mean) / 2.0)
        if abs(updated - threshold) < tolerance:
            return updated
        threshold = updated
    return threshold


def compute_isodata_threshold(image: np.ndarray) -> float:
    gray = to_grayscale(image)
    histogram = np.bincount(gray.ravel(), minlength=256)
    return iterate_isodata_threshold(histogram, initial_threshold=float(gray.mean()))


class OtsuThresholdPreprocessor(BasePreprocessor):
    def __init__(self, invert: bool = False, gaussian_kernel: int = 0) -> None:
        if gaussian_kernel < 0 or (gaussian_kernel > 0 and gaussian_kernel % 2 == 0):
            raise ValueError("gaussian_kernel must be 0 or a positive odd integer")
        self._invert = invert
        self._gaussian_kernel = gaussian_kernel

    @property
    def name(self) -> str:
        return "otsu"

    def process(self, image: np.ndarray) -> np.ndarray:
        gray = to_grayscale(image)
        if self._gaussian_kernel > 0:
            gray = cv2.GaussianBlur(
                gray,
                (self._gaussian_kernel, self._gaussian_kernel),
                0.0,
                borderType=cv2.BORDER_REFLECT,
            )
        flag = cv2.THRESH_BINARY_INV if self._invert else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        return ensure_uint8(mask)


class AdaptiveThresholdPreprocessor(BasePreprocessor):
    def __init__(
        self,
        block_size: int = 15,
        c_offset: float = 5.0,
        invert: bool = True,
    ) -> None:
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError(
                f"block_size must be an odd integer >= 3, got {block_size}"
            )
        self._block_size = block_size
        self._c_offset = c_offset
        self._invert = invert

    @property
    def name(self) -> str:
        return "adaptive_threshold"

    def process(self, image: np.ndarray) -> np.ndarray:
        gray = to_grayscale(image)
        flag = cv2.THRESH_BINARY_INV if self._invert else cv2.THRESH_BINARY
        mask = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            flag,
            self._block_size,
            self._c_offset,
        )
        return ensure_uint8(mask)


class MorphologyCleanupPreprocessor(BasePreprocessor):
    _OPERATIONS: ClassVar[dict[str, int]] = {
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "tophat": cv2.MORPH_TOPHAT,
        "blackhat": cv2.MORPH_BLACKHAT,
    }

    def __init__(
        self,
        operation: str = "close",
        kernel_size: tuple[int, int] = (3, 3),
        iterations: int = 1,
    ) -> None:
        if operation not in self._OPERATIONS:
            raise ValueError(f"Unsupported morphology operation: {operation}")
        if kernel_size[0] <= 0 or kernel_size[1] <= 0 or iterations <= 0:
            raise ValueError("kernel_size and iterations must be > 0")
        self._operation = operation
        self._kernel_size = kernel_size
        self._iterations = iterations

    @property
    def name(self) -> str:
        return f"morph_{self._operation}"

    def process(self, image: np.ndarray) -> np.ndarray:
        gray = to_grayscale(image)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self._kernel_size)
        output = cv2.morphologyEx(
            gray,
            self._OPERATIONS[self._operation],
            kernel,
            iterations=self._iterations,
            borderType=cv2.BORDER_REPLICATE,
        )
        return ensure_uint8(output)
