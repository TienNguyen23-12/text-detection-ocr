import cv2
import numpy as np

from src.preprocessing.base import LuminancePreprocessor, compute_gaussian_kernel_size


class MedianDenoisePreprocessor(LuminancePreprocessor):
    def __init__(self, kernel_size: int = 3) -> None:
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                f"Median kernel_size must be an odd integer >= 3, got {kernel_size}"
            )
        self._kernel_size = kernel_size

    @property
    def name(self) -> str:
        return f"median_{self._kernel_size}"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        return cv2.medianBlur(channel, self._kernel_size)


class GaussianDenoisePreprocessor(LuminancePreprocessor):
    def __init__(self, sigma: float = 1.0, kernel_size: int | None = None) -> None:
        if sigma <= 0.0:
            raise ValueError(f"Gaussian sigma must be > 0, got {sigma}")
        resolved_kernel = (
            compute_gaussian_kernel_size(sigma) if kernel_size is None else kernel_size
        )
        if resolved_kernel < 3 or resolved_kernel % 2 == 0:
            raise ValueError(
                "Gaussian kernel_size must be an odd integer >= 3, "
                f"got {resolved_kernel}"
            )
        self._sigma = sigma
        self._kernel_size = resolved_kernel

    @property
    def name(self) -> str:
        return f"gaussian_{self._kernel_size}"

    @property
    def kernel_size(self) -> int:
        return self._kernel_size

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(
            channel,
            (self._kernel_size, self._kernel_size),
            sigmaX=self._sigma,
            sigmaY=self._sigma,
            borderType=cv2.BORDER_REFLECT,
        )


class AdaptiveMedianDenoisePreprocessor(LuminancePreprocessor):
    def __init__(self, max_kernel_size: int = 7) -> None:
        if max_kernel_size < 3 or max_kernel_size % 2 == 0:
            raise ValueError(
                f"max_kernel_size must be an odd integer >= 3, got {max_kernel_size}"
            )
        self._max_kernel_size = max_kernel_size

    @property
    def name(self) -> str:
        return f"adaptive_median_{self._max_kernel_size}"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        z_xy = channel.astype(np.int16)
        output = channel.copy()
        pending = np.ones(channel.shape, dtype=bool)

        for kernel_size in range(3, self._max_kernel_size + 1, 2):
            if not np.any(pending):
                break
            structuring_element = cv2.getStructuringElement(
                cv2.MORPH_RECT, (kernel_size, kernel_size)
            )
            z_min = cv2.erode(
                channel, structuring_element, borderType=cv2.BORDER_REFLECT
            ).astype(np.int16)
            z_max = cv2.dilate(
                channel, structuring_element, borderType=cv2.BORDER_REFLECT
            ).astype(np.int16)
            z_med = cv2.medianBlur(channel, kernel_size).astype(np.int16)

            level_a_pass = pending & (z_med > z_min) & (z_med < z_max)
            keep_original = level_a_pass & (z_xy > z_min) & (z_xy < z_max)
            use_median = level_a_pass & ~keep_original

            output[keep_original] = channel[keep_original]
            output[use_median] = z_med[use_median].astype(np.uint8)
            pending[level_a_pass] = False

            if kernel_size == self._max_kernel_size and np.any(pending):
                output[pending] = z_med[pending].astype(np.uint8)
                pending[:] = False

        return output
