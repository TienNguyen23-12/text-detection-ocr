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
