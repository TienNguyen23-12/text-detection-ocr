import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_float32
from src.preprocessing.base import LuminancePreprocessor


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
    def __init__(
        self,
        blur_laplacian_threshold: float = 180.0,
        deblur_sigma: float = 1.2,
        deblur_weight_k: float = 1.4,
        denoise_kernel_size: int = 3,
    ) -> None:
        if blur_laplacian_threshold <= 0.0:
            raise ValueError("blur_laplacian_threshold must be > 0")
        if deblur_sigma <= 0.0 or deblur_weight_k <= 0.0:
            raise ValueError("deblur_sigma and deblur_weight_k must be > 0")
        if denoise_kernel_size < 3 or denoise_kernel_size % 2 == 0:
            raise ValueError("denoise_kernel_size must be an odd integer >= 3")
        self._blur_threshold = blur_laplacian_threshold
        self._deblur_sigma = deblur_sigma
        self._deblur_weight_k = deblur_weight_k
        self._denoise_kernel_size = denoise_kernel_size

    @property
    def name(self) -> str:
        return "adaptive_restore"

    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        float_channel = to_float32(channel)
        laplacian_var = float(cv2.Laplacian(float_channel, cv2.CV_32F).var())
        if laplacian_var < self._blur_threshold:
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
        return cv2.medianBlur(channel, self._denoise_kernel_size)
