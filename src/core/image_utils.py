import cv2
import numpy as np

from src.core.models import BoundingBox, RecognizedText


def validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("Image must be a non-empty 2D or 3D numpy ndarray")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported channel count: {image.shape[2]}")


def to_float32(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    return image.astype(np.float32, copy=True)


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    finite = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    clipped = np.clip(finite, 0.0, 255.0)
    return np.rint(clipped).astype(np.uint8)


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    uint8_image = ensure_uint8(image)
    if uint8_image.ndim == 2:
        return cv2.cvtColor(uint8_image, cv2.COLOR_GRAY2BGR)
    if uint8_image.shape[2] == 1:
        return cv2.cvtColor(uint8_image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if uint8_image.shape[2] == 4:
        return cv2.cvtColor(uint8_image, cv2.COLOR_BGRA2BGR)
    return uint8_image.copy()


def to_grayscale(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    uint8_image = ensure_uint8(image)
    if uint8_image.ndim == 2:
        return uint8_image
    if uint8_image.shape[2] == 1:
        return uint8_image[:, :, 0].copy()
    if uint8_image.shape[2] == 4:
        return cv2.cvtColor(uint8_image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(uint8_image, cv2.COLOR_BGR2GRAY)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(ensure_bgr(image), cv2.COLOR_BGR2RGB)


def bgr_to_hsi(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bgr = to_float32(ensure_bgr(image)) / 255.0
    blue = bgr[:, :, 0]
    green = bgr[:, :, 1]
    red = bgr[:, :, 2]

    rgb_sum = red + green + blue
    intensity = (rgb_sum / 3.0).astype(np.float32)

    min_rgb = np.minimum(np.minimum(red, green), blue)
    safe_sum = np.where(rgb_sum > 1e-8, rgb_sum, 1.0)
    saturation = np.where(rgb_sum > 1e-8, 1.0 - (3.0 * min_rgb / safe_sum), 0.0)
    saturation = np.clip(saturation, 0.0, 1.0).astype(np.float32)

    numerator = 0.5 * ((red - green) + (red - blue))
    radicand = np.maximum(((red - green) ** 2) + ((red - blue) * (green - blue)), 0.0)
    denominator = np.sqrt(radicand)
    safe_denom = np.where(denominator > 1e-8, denominator, 1.0)
    cos_theta = np.where(denominator > 1e-8, numerator / safe_denom, 0.0)
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    hue = np.where(blue <= green, theta, (2.0 * np.pi) - theta).astype(np.float32)
    return hue, saturation, intensity


def hsi_to_bgr(
    hue: np.ndarray,
    saturation: np.ndarray,
    intensity: np.ndarray,
) -> np.ndarray:
    h = np.mod(hue.astype(np.float32), 2.0 * np.pi)
    s = np.clip(saturation.astype(np.float32), 0.0, 1.0)
    i = np.clip(intensity.astype(np.float32), 0.0, 1.0)

    red = np.zeros_like(i, dtype=np.float32)
    green = np.zeros_like(i, dtype=np.float32)
    blue = np.zeros_like(i, dtype=np.float32)

    two_pi_over_3 = 2.0 * np.pi / 3.0
    four_pi_over_3 = 4.0 * np.pi / 3.0
    pi_over_3 = np.pi / 3.0

    sector_1 = h < two_pi_over_3
    sector_2 = (h >= two_pi_over_3) & (h < four_pi_over_3)
    sector_3 = ~(sector_1 | sector_2)

    if np.any(sector_1):
        h1 = h[sector_1]
        s1 = s[sector_1]
        i1 = i[sector_1]
        b1 = i1 * (1.0 - s1)
        r1 = i1 * (1.0 + (s1 * np.cos(h1)) / np.cos(pi_over_3 - h1))
        g1 = (3.0 * i1) - (r1 + b1)
        red[sector_1], green[sector_1], blue[sector_1] = r1, g1, b1

    if np.any(sector_2):
        h2 = h[sector_2] - two_pi_over_3
        s2 = s[sector_2]
        i2 = i[sector_2]
        r2 = i2 * (1.0 - s2)
        g2 = i2 * (1.0 + (s2 * np.cos(h2)) / np.cos(pi_over_3 - h2))
        b2 = (3.0 * i2) - (r2 + g2)
        red[sector_2], green[sector_2], blue[sector_2] = r2, g2, b2

    if np.any(sector_3):
        h3 = h[sector_3] - four_pi_over_3
        s3 = s[sector_3]
        i3 = i[sector_3]
        g3 = i3 * (1.0 - s3)
        b3 = i3 * (1.0 + (s3 * np.cos(h3)) / np.cos(pi_over_3 - h3))
        r3 = (3.0 * i3) - (g3 + b3)
        red[sector_3], green[sector_3], blue[sector_3] = r3, g3, b3

    bgr = np.stack([blue, green, red], axis=-1)
    return ensure_uint8(np.clip(bgr, 0.0, 1.0) * 255.0)


def crop_bounding_box(
    image: np.ndarray,
    box: BoundingBox,
    padding: int = 0,
) -> np.ndarray | None:
    validate_image(image)
    height, width = image.shape[:2]
    safe_pad = max(0, padding)
    x1 = max(0, box.x_min - safe_pad)
    y1 = max(0, box.y_min - safe_pad)
    x2 = min(width, box.x_max + safe_pad)
    y2 = min(height, box.y_max + safe_pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def draw_ocr_overlay(
    image: np.ndarray,
    detections: list[RecognizedText],
) -> np.ndarray:
    canvas = ensure_bgr(image)

    for item in detections:
        box = item.box
        if box.polygon:
            points = np.array(box.polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                canvas, [points], isClosed=True, color=(0, 255, 0), thickness=2
            )
        else:
            cv2.rectangle(
                canvas, (box.x_min, box.y_min), (box.x_max, box.y_max), (0, 255, 0), 2
            )

        label = (
            f"{item.text} ({item.confidence:.2f})"
            if item.text
            else f"{item.confidence:.2f}"
        )
        text_y = max(14, box.y_min - 6)
        cv2.putText(
            canvas,
            label,
            (box.x_min, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return canvas
