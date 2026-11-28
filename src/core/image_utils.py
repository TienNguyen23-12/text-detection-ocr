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
            cv2.polylines(canvas, [points], isClosed=True, color=(0, 255, 0), thickness=2)
        else:
            cv2.rectangle(canvas, (box.x_min, box.y_min), (box.x_max, box.y_max), (0, 255, 0), 2)

        label = f"{item.text} ({item.confidence:.2f})" if item.text else f"{item.confidence:.2f}"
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
