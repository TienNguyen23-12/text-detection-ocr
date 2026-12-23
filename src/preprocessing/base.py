import math
from abc import abstractmethod

import numpy as np

from src.core.image_utils import (
    bgr_to_hsi,
    ensure_bgr,
    ensure_uint8,
    hsi_to_bgr,
    to_float32,
    to_grayscale,
    validate_image,
)
from src.core.interfaces import BasePreprocessor


def compute_gaussian_kernel_size(sigma: float) -> int:
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    size = max(3, math.ceil(6.0 * sigma))
    return size if size % 2 == 1 else size + 1


class LuminancePreprocessor(BasePreprocessor):
    def process(self, image: np.ndarray) -> np.ndarray:
        validate_image(image)
        if image.ndim == 2 or image.shape[2] == 1:
            gray = to_grayscale(image)
            return ensure_uint8(self._process_luminance(gray))

        bgr = ensure_bgr(image)
        hue, saturation, intensity = bgr_to_hsi(bgr)
        intensity_u8 = ensure_uint8(intensity * 255.0)
        processed_u8 = ensure_uint8(self._process_luminance(intensity_u8))
        if np.array_equal(processed_u8, intensity_u8):
            return bgr
        return hsi_to_bgr(hue, saturation, to_float32(processed_u8) / 255.0)

    @abstractmethod
    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        raise NotImplementedError
