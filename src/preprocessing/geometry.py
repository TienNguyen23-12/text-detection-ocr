import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_grayscale, validate_image
from src.core.interfaces import BasePreprocessor


class DeskewPreprocessor(BasePreprocessor):
    def __init__(self, min_angle_deg: float = 0.5, max_angle_deg: float = 45.0) -> None:
        if min_angle_deg < 0.0 or max_angle_deg <= min_angle_deg:
            raise ValueError("Require 0 <= min_angle_deg < max_angle_deg")
        self._min_angle_deg = min_angle_deg
        self._max_angle_deg = max_angle_deg

    @property
    def name(self) -> str:
        return "deskew"

    def process(self, image: np.ndarray) -> np.ndarray:
        validate_image(image)
        angle = self.estimate_skew_angle(image)
        if abs(angle) < self._min_angle_deg or abs(angle) > self._max_angle_deg:
            return ensure_uint8(image).copy()

        height, width = image.shape[:2]
        center = (width / 2.0, height / 2.0)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            ensure_uint8(image),
            rotation_matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return ensure_uint8(rotated)

    def estimate_skew_angle(self, image: np.ndarray) -> float:
        gray = to_grayscale(image)
        if float(np.ptp(gray)) < 1e-6:
            return 0.0

        flag = (
            cv2.THRESH_BINARY_INV if float(np.mean(gray)) > 127.0 else cv2.THRESH_BINARY
        )
        _, binary = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)
        if coords is None or len(coords) < 10:
            return 0.0

        rect = cv2.minAreaRect(coords)
        box_width, box_height = rect[1]
        raw_angle = float(rect[2])
        if box_width < box_height:
            raw_angle += 90.0
        if raw_angle > 45.0:
            raw_angle -= 90.0
        if raw_angle < -45.0:
            raw_angle += 90.0
        return raw_angle
