import cv2
import numpy as np

from src.preprocessing.base import LuminancePreprocessor


class MedianDenoisePreprocessor(LuminancePreprocessor):
    def __init__(self, kernel_size: int = 3) -> None:
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f"Median kernel_size must be an odd integer >= 3, got {kernel_size}")
        self._kernel_size = kernel_size

    @property
    def name(self) -> str:
        return f"median_{self._kernel_size}"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        return cv2.medianBlur(channel, self._kernel_size)


class BilateralDenoisePreprocessor(LuminancePreprocessor):
    def __init__(
        self,
        diameter: int = 5,
        sigma_color: float = 50.0,
        sigma_space: float = 50.0,
    ) -> None:
        if diameter <= 0 or sigma_color <= 0.0 or sigma_space <= 0.0:
            raise ValueError("Bilateral filter parameters must be strictly positive")
        self._diameter = diameter
        self._sigma_color = sigma_color
        self._sigma_space = sigma_space

    @property
    def name(self) -> str:
        return "bilateral"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(
            channel,
            d=self._diameter,
            sigmaColor=self._sigma_color,
            sigmaSpace=self._sigma_space,
            borderType=cv2.BORDER_REFLECT,
        )
