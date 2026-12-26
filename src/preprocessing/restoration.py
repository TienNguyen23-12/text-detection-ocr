from typing import ClassVar

import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_float32
from src.preprocessing.base import LuminancePreprocessor
from src.preprocessing.denoise import GaussianDenoisePreprocessor


class WienerDeblurPreprocessor(LuminancePreprocessor):
    def __init__(
        self,
        kernel_size: int = 5,
        angle_deg: float = 0.0,
        noise_ratio_k: float = 0.01,
    ) -> None:
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                f"Wiener kernel_size must be an odd integer >= 3, got {kernel_size}"
            )
        if noise_ratio_k <= 0.0:
            raise ValueError(f"Wiener noise_ratio_k must be > 0, got {noise_ratio_k}")
        self._kernel_size = kernel_size
        self._angle_deg = angle_deg
        self._noise_ratio_k = noise_ratio_k

    @property
    def name(self) -> str:
        return "wiener_deblur"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        float_channel = to_float32(channel)
        height, width = float_channel.shape
        padded_height = max(2 * height, self._kernel_size * 2)
        padded_width = max(2 * width, self._kernel_size * 2)
        pad_bottom = padded_height - height
        pad_right = padded_width - width
        border_mode = (
            cv2.BORDER_REFLECT
            if pad_bottom < height and pad_right < width
            else cv2.BORDER_REPLICATE
        )

        padded_image = cv2.copyMakeBorder(
            float_channel,
            0,
            pad_bottom,
            0,
            pad_right,
            border_mode,
        )
        psf = self._build_motion_psf()
        padded_psf = np.zeros((padded_height, padded_width), dtype=np.float32)
        center_y, center_x = padded_height // 2, padded_width // 2
        half_k = self._kernel_size // 2
        padded_psf[
            center_y - half_k : center_y + half_k + 1,
            center_x - half_k : center_x + half_k + 1,
        ] = psf
        shifted_psf = np.fft.ifftshift(padded_psf)

        spectrum_g = np.fft.fft2(padded_image)
        transfer_h = np.fft.fft2(shifted_psf)
        wiener_filter = np.conj(transfer_h) / (
            (np.abs(transfer_h) ** 2) + self._noise_ratio_k
        )
        restored = np.real(np.fft.ifft2(wiener_filter * spectrum_g))[:height, :width]
        return ensure_uint8(restored)

    def _build_motion_psf(self) -> np.ndarray:
        kernel = np.zeros((self._kernel_size, self._kernel_size), dtype=np.float32)
        center = self._kernel_size // 2
        kernel[center, :] = 1.0
        rotation_matrix = cv2.getRotationMatrix2D(
            (center, center), self._angle_deg, 1.0
        )
        rotated = cv2.warpAffine(
            kernel, rotation_matrix, (self._kernel_size, self._kernel_size)
        )
        weight_sum = float(rotated.sum())
        if weight_sum > 0.0:
            rotated /= weight_sum
        return rotated


class AdaptiveBlurSharpnessPreprocessor(LuminancePreprocessor):
    _NOISE_KERNEL: ClassVar[np.ndarray] = np.array(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32
    )
    _NOISE_KERNEL_NORM: ClassVar[float] = 6.0
    _MAD_TO_SIGMA: ClassVar[float] = 0.6745
    _NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    def __init__(
        self,
        blur_sharpness_threshold: float = 0.2,
        deblur_sigma: float = 1.0,
        deblur_weight_k: float = 0.85,
        denoise_kernel_size: int = 3,
        impulse_diff_threshold: float = 40.0,
        impulse_ratio_threshold: float = 0.003,
        measurement_long_side: int = 1000,
        gaussian_noise_sigma_threshold: float = 2.0,
        gaussian_denoise_sigma: float = 0.5,
    ) -> None:
        if blur_sharpness_threshold <= 0.0:
            raise ValueError("blur_sharpness_threshold must be > 0")
        if gaussian_noise_sigma_threshold <= 0.0:
            raise ValueError("gaussian_noise_sigma_threshold must be > 0")
        if deblur_sigma <= 0.0 or deblur_weight_k <= 0.0:
            raise ValueError("deblur_sigma and deblur_weight_k must be > 0")
        if denoise_kernel_size < 3 or denoise_kernel_size % 2 == 0:
            raise ValueError("denoise_kernel_size must be an odd integer >= 3")
        if impulse_diff_threshold <= 0.0 or not 0.0 <= impulse_ratio_threshold <= 1.0:
            raise ValueError("invalid impulse noise threshold parameters")
        if measurement_long_side <= 0:
            raise ValueError("measurement_long_side must be > 0")
        self._measurement_long_side = measurement_long_side
        self._noise_sigma_threshold = gaussian_noise_sigma_threshold
        self._gaussian_denoiser = GaussianDenoisePreprocessor(
            sigma=gaussian_denoise_sigma
        )
        self._blur_threshold = blur_sharpness_threshold
        self._deblur_sigma = deblur_sigma
        self._deblur_weight_k = deblur_weight_k
        self._denoise_kernel_size = denoise_kernel_size
        self._impulse_diff_threshold = impulse_diff_threshold
        self._impulse_ratio_threshold = impulse_ratio_threshold

    @property
    def name(self) -> str:
        return "adaptive_restore"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        float_channel = to_float32(channel)
        if self._has_isolated_impulse_noise(float_channel):
            return cv2.medianBlur(channel, self._denoise_kernel_size)

        measured_channel = self._downscale_for_measurement(float_channel)
        if self._estimate_noise_sigma(measured_channel) >= self._noise_sigma_threshold:
            return self._gaussian_denoiser.process(channel)

        if self._measure_sharpness(measured_channel) < self._blur_threshold:
            blurred = cv2.GaussianBlur(
                float_channel,
                (5, 5),
                sigmaX=self._deblur_sigma,
                sigmaY=self._deblur_sigma,
                borderType=cv2.BORDER_REFLECT,
            )
            sharpened = float_channel + self._deblur_weight_k * (
                float_channel - blurred
            )
            return ensure_uint8(sharpened)
        return channel.copy()

    def _estimate_noise_sigma(self, measured_channel: np.ndarray) -> float:
        if min(measured_channel.shape[:2]) < 3:
            return 0.0
        response = cv2.filter2D(
            measured_channel,
            cv2.CV_32F,
            self._NOISE_KERNEL,
            borderType=cv2.BORDER_REFLECT,
        )[1:-1, 1:-1]
        return float(
            np.median(np.abs(response)) / (self._MAD_TO_SIGMA * self._NOISE_KERNEL_NORM)
        )

    def _measure_sharpness(self, measured_channel: np.ndarray) -> float:
        laplacian_var = float(cv2.Laplacian(measured_channel, cv2.CV_32F).var())
        return laplacian_var / max(float(measured_channel.var()), 1.0)

    def _downscale_for_measurement(self, float_channel: np.ndarray) -> np.ndarray:
        long_side = max(float_channel.shape[:2])
        if long_side <= self._measurement_long_side:
            return float_channel
        scale = self._measurement_long_side / long_side
        return cv2.resize(
            float_channel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )

    def _has_isolated_impulse_noise(self, float_channel: np.ndarray) -> bool:
        height, width = float_channel.shape[:2]
        if height < 3 or width < 3:
            return False
        padded = np.pad(float_channel, 1, mode="edge")
        min_neighbor = np.full(
            (height, width), np.finfo(np.float32).max, dtype=np.float32
        )
        max_neighbor = np.full(
            (height, width), np.finfo(np.float32).min, dtype=np.float32
        )
        for dy, dx in self._NEIGHBOR_OFFSETS:
            neighbor = padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
            np.minimum(min_neighbor, neighbor, out=min_neighbor)
            np.maximum(max_neighbor, neighbor, out=max_neighbor)
        is_salt = float_channel > (max_neighbor + self._impulse_diff_threshold)
        is_pepper = float_channel < (min_neighbor - self._impulse_diff_threshold)
        impulse_ratio = float(np.mean(is_salt | is_pepper))
        return impulse_ratio >= self._impulse_ratio_threshold
