import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_float32
from src.preprocessing.base import LuminancePreprocessor, compute_gaussian_kernel_size


class HistogramEqualizationPreprocessor(LuminancePreprocessor):
    @property
    def name(self) -> str:
        return "histogram_equalization"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        return cv2.equalizeHist(channel)


class ClaheContrastPreprocessor(LuminancePreprocessor):
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        skip_local_dynamic_range: float | None = None,
    ) -> None:
        if clip_limit <= 0.0:
            raise ValueError(f"clip_limit must be > 0, got {clip_limit}")
        if skip_local_dynamic_range is not None and skip_local_dynamic_range <= 0.0:
            raise ValueError(
                f"skip_local_dynamic_range must be > 0, got {skip_local_dynamic_range}"
            )
        if tile_grid_size[0] <= 0 or tile_grid_size[1] <= 0:
            raise ValueError(
                f"tile_grid_size dimensions must be > 0, got {tile_grid_size}"
            )
        self._clip_limit = clip_limit
        self._tile_grid_size = tile_grid_size
        self._skip_local_dynamic_range = skip_local_dynamic_range

    @property
    def name(self) -> str:
        return "clahe"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        if self._is_local_dynamic_range_wide_enough(channel):
            return channel.copy()
        clahe = cv2.createCLAHE(
            clipLimit=self._clip_limit, tileGridSize=self._tile_grid_size
        )
        return clahe.apply(channel)

    def _is_local_dynamic_range_wide_enough(self, channel: np.ndarray) -> bool:
        if self._skip_local_dynamic_range is None:
            return False
        return (
            self._median_tile_dynamic_range(channel) >= self._skip_local_dynamic_range
        )

    def _median_tile_dynamic_range(self, channel: np.ndarray) -> float:
        tiles_x, tiles_y = self._tile_grid_size
        tile_ranges = [
            float(np.ptp(np.percentile(tile, (2.0, 98.0))))
            for band in np.array_split(channel, tiles_y, axis=0)
            for tile in np.array_split(band, tiles_x, axis=1)
            if tile.size > 0
        ]
        return float(np.median(tile_ranges))


class FlatFieldPreprocessor(LuminancePreprocessor):
    def __init__(
        self,
        min_unevenness: float = 0.5,
        max_background_step: float = 0.02,
        kernel_size: int = 31,
        reference_long_side: int = 1200,
    ) -> None:
        if min_unevenness < 0.0:
            raise ValueError(f"min_unevenness must be >= 0, got {min_unevenness}")
        if max_background_step <= 0.0:
            raise ValueError(
                f"max_background_step must be > 0, got {max_background_step}"
            )
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be an odd integer >= 3, got {kernel_size}"
            )
        if reference_long_side <= 0:
            raise ValueError(
                f"reference_long_side must be > 0, got {reference_long_side}"
            )
        self._min_unevenness = min_unevenness
        self._max_background_step = max_background_step
        self._kernel_size = kernel_size
        self._reference_long_side = reference_long_side

    @property
    def name(self) -> str:
        return "flat_field"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        background = self._estimate_background(self._downscale_to_reference(channel))
        if not self._is_soft_shadow(background):
            return channel.copy()
        height, width = channel.shape
        if background.shape != channel.shape:
            background = cv2.resize(
                background, (width, height), interpolation=cv2.INTER_LINEAR
            )
        flattened = to_float32(channel) / np.maximum(background, 1.0) * 255.0
        return ensure_uint8(np.clip(flattened, 0.0, 255.0))

    def _downscale_to_reference(self, channel: np.ndarray) -> np.ndarray:
        scale = self._reference_long_side / max(channel.shape)
        if scale >= 1.0:
            return channel
        return cv2.resize(
            channel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )

    def _estimate_background(self, channel: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self._kernel_size, self._kernel_size)
        )
        closed = cv2.morphologyEx(
            channel, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE
        )
        smoothed = cv2.GaussianBlur(
            closed,
            (self._kernel_size, self._kernel_size),
            0,
            borderType=cv2.BORDER_REFLECT,
        )
        return to_float32(smoothed)

    def _is_soft_shadow(self, background: np.ndarray) -> bool:
        low, high = np.percentile(background, (5.0, 95.0))
        brightest = max(float(high), 1.0)
        if float(high - low) / brightest < self._min_unevenness:
            return False
        step_y, step_x = np.gradient(background)
        largest_step = float(np.hypot(step_x, step_y).max()) / brightest
        return largest_step <= self._max_background_step


class HomomorphicIlluminationPreprocessor(LuminancePreprocessor):
    _NORMALIZATION_PERCENTILES: tuple[float, float] = (1.0, 99.0)

    def __init__(
        self,
        gamma_low: float = 0.5,
        gamma_high: float = 1.5,
        cutoff: float = 30.0,
        slope_c: float = 1.0,
    ) -> None:
        if gamma_low <= 0.0 or gamma_high <= gamma_low:
            raise ValueError("Require 0 < gamma_low < gamma_high")
        if cutoff <= 0.0 or slope_c <= 0.0:
            raise ValueError("cutoff and slope_c must be > 0")
        self._gamma_low = gamma_low
        self._gamma_high = gamma_high
        self._cutoff = cutoff
        self._slope_c = slope_c

    @property
    def name(self) -> str:
        return "homomorphic"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        float_channel = to_float32(channel)
        if float(np.ptp(float_channel)) < 1e-6:
            return ensure_uint8(float_channel)

        height, width = float_channel.shape
        padded_height, padded_width = 2 * height, 2 * width
        padded = cv2.copyMakeBorder(
            np.log1p(float_channel),
            0,
            height,
            0,
            width,
            cv2.BORDER_REFLECT,
        )

        spectrum = np.fft.fftshift(np.fft.fft2(padded))
        transfer = self._build_transfer_matrix(padded_height, padded_width)
        spatial = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * transfer)))[
            :height, :width
        ]
        restored = np.expm1(np.clip(spatial, -10.0, 10.0))

        low, high = np.percentile(restored, self._NORMALIZATION_PERCENTILES)
        if float(high - low) < 1e-6:
            return ensure_uint8(float_channel)
        return ensure_uint8((restored - low) / (high - low) * 255.0)

    def _build_transfer_matrix(self, height: int, width: int) -> np.ndarray:
        u = np.arange(height, dtype=np.float32) - (height / 2.0)
        v = np.arange(width, dtype=np.float32) - (width / 2.0)
        grid_v, grid_u = np.meshgrid(v, u)
        distance_sq = (grid_u**2) + (grid_v**2)
        exponent = -self._slope_c * (distance_sq / (self._cutoff**2))
        return (self._gamma_high - self._gamma_low) * (
            1.0 - np.exp(exponent)
        ) + self._gamma_low


class UnsharpMaskPreprocessor(LuminancePreprocessor):
    def __init__(self, sigma: float = 1.0, weight_k: float = 1.0) -> None:
        if sigma <= 0.0:
            raise ValueError(f"Unsharp sigma must be > 0, got {sigma}")
        if weight_k <= 0.0:
            raise ValueError(f"Unsharp weight_k must be > 0, got {weight_k}")
        self._sigma = sigma
        self._weight_k = weight_k
        self._kernel_size = compute_gaussian_kernel_size(sigma)

    @property
    def name(self) -> str:
        return "highboost" if self._weight_k > 1.0 else "unsharp_mask"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        float_channel = to_float32(channel)
        blurred = cv2.GaussianBlur(
            float_channel,
            (self._kernel_size, self._kernel_size),
            sigmaX=self._sigma,
            sigmaY=self._sigma,
            borderType=cv2.BORDER_REFLECT,
        )
        detail_mask = float_channel - blurred
        sharpened = float_channel + (self._weight_k * detail_mask)
        return ensure_uint8(sharpened)


class GammaContrastPreprocessor(LuminancePreprocessor):
    def __init__(self, gamma: float = 1.0, gain_c: float = 1.0) -> None:
        if gamma <= 0.0 or gain_c <= 0.0:
            raise ValueError("Gamma and gain_c must be strictly positive")
        self._gamma = gamma
        self._gain_c = gain_c

    @property
    def name(self) -> str:
        return "gamma"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        normalized = to_float32(channel) / 255.0
        transformed = self._gain_c * np.power(normalized, self._gamma)
        return ensure_uint8(np.clip(transformed, 0.0, 1.0) * 255.0)
