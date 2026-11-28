from abc import abstractmethod
import cv2
import numpy as np

from src.core.image_utils import ensure_bgr, ensure_uint8, to_grayscale, validate_image
from src.core.interfaces import BasePreprocessor


class LuminancePreprocessor(BasePreprocessor):
    def process(self, image: np.ndarray) -> np.ndarray:
        validate_image(image)
        if image.ndim == 2 or image.shape[2] == 1:
            gray = to_grayscale(image)
            return ensure_uint8(self._process_luminance(gray))

        bgr = ensure_bgr(image)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        processed_l = ensure_uint8(self._process_luminance(l_channel))
        merged = cv2.merge([processed_l, a_channel, b_channel])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @abstractmethod
    def _process_luminance(self, channel: np.ndarray) -> np.ndarray:
        raise NotImplementedError
