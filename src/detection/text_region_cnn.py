from pathlib import Path
from typing import Any, ClassVar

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
    _NEGLIGIBLE_WEIGHT_MAGNITUDE: ClassVar[float] = 1e-30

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
        if model is None and weights_path is None:
            raise FileNotFoundError(
                "CNN weights not found. Select best_text_cnn.pth or pass a model"
            )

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
        candidate_slices: list[tuple[BoundingBox, int, int]] = []

        for box in candidates:
            box_patches = self._extract_box_patches(gray, box)
            if not box_patches:
                continue
            start_idx = len(patches)
            patches.extend(box_patches)
            candidate_slices.append((box, start_idx, len(patches)))

        if not patches:
            return []

        batch_array = np.stack(patches, axis=0).astype(np.float32)
        batch_tensor = torch.from_numpy(batch_array).to(self._device)

        with torch.no_grad():
            logits = self._model(batch_tensor)
            probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()

        accepted: list[BoundingBox] = []
        for box, start_idx, end_idx in candidate_slices:
            prob = max(float(p) for p in probabilities[start_idx:end_idx])
            if prob < self._confidence_threshold:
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

    def _extract_box_patches(
        self,
        gray: np.ndarray,
        box: BoundingBox,
    ) -> list[np.ndarray]:
        roi = crop_bounding_box(gray, box, padding=self._roi_padding_px)
        if roi is None:
            return []
        roi_height, roi_width = roi.shape[:2]
        aspect_ratio = box.width / float(max(1, box.height))
        if aspect_ratio <= 3.5 or roi_width <= roi_height * 3:
            return [self._prepare_patch(roi)]

        target_height, target_width = self._patch_size
        window_width = min(roi_width, max(int(round(roi_height * 2.5)), target_width))
        if window_width >= roi_width:
            return [self._prepare_patch(roi)]

        stride = max(1.0, window_width * 0.6)
        num_windows = min(
            5, max(2, int(np.ceil((roi_width - window_width) / stride)) + 1)
        )
        starts = np.linspace(0, roi_width - window_width, num=num_windows, dtype=int)
        seen_starts: list[int] = []
        for start_x in starts.tolist():
            if start_x not in seen_starts:
                seen_starts.append(start_x)
        return [
            self._prepare_patch(roi[:, sx : sx + window_width]) for sx in seen_starts
        ]

    def _prepare_patch(self, roi: np.ndarray) -> np.ndarray:
        target_height, target_width = self._patch_size
        resized, _, _ = self._augmentor.resize_with_pad(
            roi,
            target_width=target_width,
            target_height=target_height,
            pad_value=0,
        )
        normalized = self._augmentor.normalize_zero_one(resized)
        return normalized[np.newaxis, :, :]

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
        self._zero_negligible_weights()

    def _zero_negligible_weights(self) -> None:
        with torch.no_grad():
            for parameter in self._model.parameters():
                negligible = parameter.abs() < self._NEGLIGIBLE_WEIGHT_MAGNITUDE
                parameter.masked_fill_(negligible, 0.0)
