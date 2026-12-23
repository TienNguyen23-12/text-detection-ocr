from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    confidence: float = 1.0
    polygon: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError(
                "Invalid bounding box coordinates: "
                f"({self.x_min}, {self.y_min}, {self.x_max}, {self.y_max})"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0.0, 1.0], got {self.confidence}")

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)


@dataclass(frozen=True)
class PipelineStageArtifact:
    stage_name: str
    image: np.ndarray
    metadata: dict[str, str | float | int] = field(default_factory=dict)


@dataclass(frozen=True)
class RecognizedText:
    box: BoundingBox
    text: str
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0.0, 1.0], got {self.confidence}")


@dataclass(frozen=True)
class PipelineResult:
    source_image: np.ndarray
    preprocessed_image: np.ndarray
    detections: list[RecognizedText]
    artifacts: list[PipelineStageArtifact]
    elapsed_ms: float
    source_to_preprocessed: np.ndarray | None = None


@dataclass(frozen=True)
class EvaluationMetrics:
    precision: float
    recall: float
    f1_score: float
    mean_iou: float
    word_accuracy: float
    character_error_rate: float
    fps: float
    mean_average_precision: float = 0.0
    word_error_rate: float = 0.0
    end_to_end_cer: float = 0.0
    map_at_75: float = 0.0
    map_50_95: float = 0.0
