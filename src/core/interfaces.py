from abc import ABC, abstractmethod

import numpy as np

from src.core.models import BoundingBox, EvaluationMetrics, RecognizedText


class BasePreprocessor(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def process(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def process_with_transform(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        return self.process(image), None


class BaseTextDetector(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        raise NotImplementedError


class BaseTextRecognizer(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        raise NotImplementedError


class BaseEvaluator(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self,
        predictions: list[list[RecognizedText]],
        ground_truths: list[list[RecognizedText]],
        latencies_ms: list[float],
    ) -> EvaluationMetrics:
        raise NotImplementedError
