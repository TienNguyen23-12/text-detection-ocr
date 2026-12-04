from pathlib import Path
from typing import Any

import numpy as np

from src.core.image_utils import crop_bounding_box, to_grayscale, validate_image
from src.core.interfaces import BaseTextDetector
from src.core.models import BoundingBox
from src.detection.classical import ClassicalMorphologyTextDetector
from src.preprocessing.augmentation import DocumentAugmentor

try:
    import torch
    from torch import nn
except ModuleNotFoundError:
    torch = None
    nn = None

_ModuleBase = nn.Module if nn is not None else object


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError(
            "PyTorch is required for TextRegionCNN and HybridCNNTextDetector"
        )


class TextRegionCNN(_ModuleBase):
    def __init__(
        self,
        input_size: tuple[int, int] = (32, 64),
        in_channels: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        _require_torch()
        super().__init__()
        height, width = input_size
        if height < 8 or width < 8 or height % 8 != 0 or width % 8 != 0:
            raise ValueError(
                "input_size height and width must be >= 8 and divisible by 8"
            )
        if in_channels <= 0 or num_classes < 2:
            raise ValueError("in_channels must be > 0 and num_classes >= 2")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")

        self.input_size = input_size
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        flattened_size = 64 * (height // 8) * (width // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, inputs: Any) -> Any:
        features = self.features(inputs)
        hidden = self.classifier[2](self.classifier[1](self.classifier[0](features)))
        return self.classifier[3](self.dropout(hidden))


class HybridCNNTextDetector(BaseTextDetector):
    def __init__(
        self,
        proposal_detector: BaseTextDetector | None = None,
        model: TextRegionCNN | None = None,
        weights_path: str | Path | None = None,
        confidence_threshold: float = 0.5,
        patch_size: tuple[int, int] = (32, 64),
        roi_padding_px: int = 2,
        device: str = "cpu",
    ) -> None:
        _require_torch()
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.0, 1.0]")
        if roi_padding_px < 0:
            raise ValueError("roi_padding_px must be >= 0")

        self._proposal_detector = (
            proposal_detector
            if proposal_detector is not None
            else ClassicalMorphologyTextDetector()
        )
        self._patch_size = patch_size
        self._model = (
            model if model is not None else TextRegionCNN(input_size=patch_size)
        )
        self._confidence_threshold = confidence_threshold
        self._roi_padding_px = roi_padding_px
        self._device = torch.device(device)
        self._augmentor = DocumentAugmentor()

        if weights_path is not None:
            self._load_weights(Path(weights_path))

        self._model.to(self._device)
        self._model.eval()

    @property
    def name(self) -> str:
        return "hybrid_cnn"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        validate_image(image)
        candidates = self._proposal_detector.detect(image)
        if not candidates:
            return []

        gray = to_grayscale(image)
        patches: list[np.ndarray] = []
        valid_candidates: list[BoundingBox] = []
        target_height, target_width = self._patch_size

        for box in candidates:
            roi = crop_bounding_box(gray, box, padding=self._roi_padding_px)
            if roi is None:
                continue
            resized, _, _ = self._augmentor.resize_with_pad(
                roi,
                target_width=target_width,
                target_height=target_height,
                pad_value=0,
            )
            normalized = self._augmentor.normalize_zero_one(resized)
            patches.append(normalized[np.newaxis, :, :])
            valid_candidates.append(box)

        if not patches:
            return []

        batch_array = np.stack(patches, axis=0).astype(np.float32)
        batch_tensor = torch.from_numpy(batch_array).to(self._device)

        with torch.no_grad():
            logits = self._model(batch_tensor)
            probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()

        accepted: list[BoundingBox] = []
        for box, prob in zip(valid_candidates, probabilities, strict=True):
            if float(prob) < self._confidence_threshold:
                continue
            accepted.append(
                BoundingBox(
                    x_min=box.x_min,
                    y_min=box.y_min,
                    x_max=box.x_max,
                    y_max=box.y_max,
                    confidence=float(np.clip(prob, 0.0, 1.0)),
                    polygon=box.polygon,
                )
            )
        return accepted

    def reload_weights(self, weights_path: str | Path) -> None:
        self._load_weights(Path(weights_path))
        self._model.to(self._device)
        self._model.eval()

    def _load_weights(self, weights_path: Path) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(f"CNN weights file not found: {weights_path}")
        checkpoint = torch.load(
            weights_path, map_location=self._device, weights_only=True
        )
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        self._model.load_state_dict(state_dict)
