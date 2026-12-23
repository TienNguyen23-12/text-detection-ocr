import cv2
import numpy as np

from src.core.image_utils import (
    ensure_uint8,
    to_float32,
    to_homogeneous,
    validate_image,
)


class DocumentAugmentor:
    def resize_with_pad(
        self,
        image: np.ndarray,
        target_width: int,
        target_height: int,
        pad_value: int = 0,
    ) -> tuple[np.ndarray, float, tuple[int, int]]:
        validate_image(image)
        if target_width <= 0 or target_height <= 0:
            raise ValueError("target_width and target_height must be > 0")

        src_height, src_width = image.shape[:2]
        scale = min(target_width / src_width, target_height / src_height)
        resized_width = max(1, round(src_width * scale))
        resized_height = max(1, round(src_height * scale))

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        uint8_image = ensure_uint8(image)
        resized = cv2.resize(
            uint8_image, (resized_width, resized_height), interpolation=interpolation
        )

        pad_left = (target_width - resized_width) // 2
        pad_right = target_width - resized_width - pad_left
        pad_top = (target_height - resized_height) // 2
        pad_bottom = target_height - resized_height - pad_top

        border_color = (
            [pad_value] * resized.shape[2] if resized.ndim == 3 else pad_value
        )
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=border_color,
        )
        return ensure_uint8(padded), float(scale), (pad_left, pad_top)

    def normalize_zero_one(self, image: np.ndarray) -> np.ndarray:
        return to_float32(image) / 255.0

    def adjust_brightness_contrast(
        self,
        image: np.ndarray,
        alpha: float = 1.0,
        beta: float = 0.0,
    ) -> np.ndarray:
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        adjusted = to_float32(image) * alpha + beta
        return ensure_uint8(adjusted)

    def add_uneven_illumination(
        self,
        image: np.ndarray,
        strength: float = 0.6,
    ) -> np.ndarray:
        validate_image(image)
        if not 0.0 < strength < 1.0:
            raise ValueError(f"strength must be in (0.0, 1.0), got {strength}")
        height, width = image.shape[:2]
        horizontal_ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)[np.newaxis, :]
        vertical_ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, np.newaxis]
        shading = 1.0 - strength * 0.5 * (horizontal_ramp + vertical_ramp)
        if image.ndim == 3:
            shading = shading[:, :, np.newaxis]
        return ensure_uint8(to_float32(image) * shading)

    def rotation_transform(
        self, image_shape: tuple[int, int], angle_deg: float
    ) -> np.ndarray:
        height, width = image_shape
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
        return to_homogeneous(matrix)

    def rotate(self, image: np.ndarray, angle_deg: float) -> np.ndarray:
        validate_image(image)
        uint8_image = ensure_uint8(image)
        height, width = uint8_image.shape[:2]
        matrix = self.rotation_transform((height, width), angle_deg)[:2]
        rotated = cv2.warpAffine(
            uint8_image,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return ensure_uint8(rotated)

    def add_salt_pepper_noise(
        self,
        image: np.ndarray,
        amount: float = 0.02,
        seed: int | None = None,
    ) -> np.ndarray:
        validate_image(image)
        if not 0.0 <= amount <= 1.0:
            raise ValueError(f"Noise amount must be in [0.0, 1.0], got {amount}")

        noisy = ensure_uint8(image).copy()
        height, width = noisy.shape[:2]
        rng = np.random.default_rng(seed)
        draws = rng.random((height, width))
        salt_mask = draws < (amount / 2.0)
        pepper_mask = (draws >= (amount / 2.0)) & (draws < amount)

        noisy[salt_mask] = 255
        noisy[pepper_mask] = 0
        return noisy

    def add_gaussian_noise(
        self,
        image: np.ndarray,
        mean: float = 0.0,
        sigma: float = 15.0,
        seed: int | None = None,
    ) -> np.ndarray:
        validate_image(image)
        if sigma < 0.0:
            raise ValueError(f"Gaussian noise sigma must be >= 0, got {sigma}")
        rng = np.random.default_rng(seed)
        noise = rng.normal(loc=mean, scale=sigma, size=image.shape).astype(np.float32)
        return ensure_uint8(to_float32(image) + noise)

    def add_motion_blur(
        self,
        image: np.ndarray,
        kernel_size: int = 5,
        angle_deg: float = 0.0,
    ) -> np.ndarray:
        validate_image(image)
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                f"Motion blur kernel_size must be odd >= 3, got {kernel_size}"
            )

        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2
        kernel[center, :] = 1.0
        matrix = cv2.getRotationMatrix2D((center, center), angle_deg, 1.0)
        rotated_kernel = cv2.warpAffine(kernel, matrix, (kernel_size, kernel_size))
        weight_sum = float(rotated_kernel.sum())
        if weight_sum > 0.0:
            rotated_kernel /= weight_sum

        blurred = cv2.filter2D(
            to_float32(image),
            -1,
            rotated_kernel,
            borderType=cv2.BORDER_REFLECT,
        )
        return ensure_uint8(blurred)
