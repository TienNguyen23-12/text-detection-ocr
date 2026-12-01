from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_float32, to_grayscale
from src.core.interfaces import BaseTextRecognizer
from src.preprocessing.augmentation import DocumentAugmentor

try:
    import torch
    from torch import nn
except ModuleNotFoundError:
    torch = None
    nn = None

_ModuleBase = nn.Module if nn is not None else object
_DEFAULT_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError(
            "PyTorch is required for CharacterCNNNet and CharacterCNNRecognizer"
        )


def segment_characters(
    roi_image: np.ndarray,
    min_width: int = 2,
    min_height: int = 4,
    min_area: int = 8,
) -> list[np.ndarray]:
    if min_width <= 0 or min_height <= 0 or min_area <= 0:
        raise ValueError("min_width, min_height, and min_area must be > 0")

    gray = to_grayscale(roi_image)
    if float(np.ptp(gray)) < 1e-6:
        return []

    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    flag = (
        cv2.THRESH_BINARY_INV
        if float(np.mean(border_pixels)) >= 127.0
        else cv2.THRESH_BINARY
    )
    _, binary = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
    binary_uint8 = ensure_uint8(binary)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        binary_uint8, connectivity=8
    )
    components: list[tuple[int, np.ndarray]] = []
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        comp_w = int(stats[label, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if comp_w < min_width or comp_h < min_height or area < min_area:
            continue
        components.append((x, binary_uint8[y : y + comp_h, x : x + comp_w].copy()))

    components.sort(key=lambda item: item[0])
    return [patch for _, patch in components]


class HuMomentsCharacterClassifier:
    def __init__(self) -> None:
        self._prototypes: dict[str, np.ndarray] = {}

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        gray = to_grayscale(image)
        normalized = to_float32(gray) / 255.0
        moments = cv2.moments(normalized)
        hu = cv2.HuMoments(moments).reshape(-1)
        log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        return log_hu.astype(np.float32)

    def fit(self, samples_by_label: dict[str, list[np.ndarray]]) -> None:
        if not samples_by_label:
            raise ValueError("samples_by_label must not be empty")

        prototypes: dict[str, np.ndarray] = {}
        for label, images in samples_by_label.items():
            if not images:
                raise ValueError(f"Sample list for label '{label}' must not be empty")
            feature_vectors = [self.extract_features(img) for img in images]
            prototypes[label] = np.mean(np.stack(feature_vectors, axis=0), axis=0)
        self._prototypes = prototypes

    def predict(self, image: np.ndarray) -> tuple[str, float]:
        if not self._prototypes:
            raise RuntimeError("Classifier must be fitted before calling predict")

        query = self.extract_features(image)
        best_label = ""
        best_distance = float("inf")
        for label, prototype in self._prototypes.items():
            distance = float(np.linalg.norm(query - prototype))
            if distance < best_distance:
                best_distance = distance
                best_label = label

        confidence = float(np.clip(1.0 / (1.0 + best_distance), 0.0, 1.0))
        return (best_label, confidence)


class CharacterCNNNet(_ModuleBase):
    def __init__(
        self,
        num_classes: int = len(_DEFAULT_CHARSET),
        input_size: tuple[int, int] = (28, 28),
        in_channels: int = 1,
    ) -> None:
        _require_torch()
        super().__init__()
        height, width = input_size
        if height < 4 or width < 4 or height % 4 != 0 or width % 4 != 0:
            raise ValueError(
                "input_size height and width must be >= 4 and divisible by 4"
            )
        if in_channels <= 0 or num_classes < 2:
            raise ValueError("in_channels must be > 0 and num_classes >= 2")

        self.input_size = input_size
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        flattened_size = 32 * (height // 4) * (width // 4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs: Any) -> Any:
        return self.classifier(self.features(inputs))


class CharacterCNNRecognizer(BaseTextRecognizer):
    def __init__(
        self,
        model: CharacterCNNNet | None = None,
        charset: str = _DEFAULT_CHARSET,
        weights_path: str | Path | None = None,
        input_size: tuple[int, int] = (28, 28),
        device: str = "cpu",
    ) -> None:
        _require_torch()
        if len(charset) < 2:
            raise ValueError("charset must contain at least 2 characters")

        self._charset = charset
        self._input_size = input_size
        self._device = torch.device(device)
        self._augmentor = DocumentAugmentor()
        self._model = (
            model
            if model is not None
            else CharacterCNNNet(num_classes=len(charset), input_size=input_size)
        )

        if weights_path is not None:
            self._load_weights(Path(weights_path))

        self._model.to(self._device)
        self._model.eval()

    @property
    def name(self) -> str:
        return "character_cnn"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        char_patches = segment_characters(roi_image)
        if not char_patches:
            return ("", 0.0)

        target_height, target_width = self._input_size
        tensors: list[np.ndarray] = []
        for patch in char_patches:
            resized, _, _ = self._augmentor.resize_with_pad(
                patch,
                target_width=target_width,
                target_height=target_height,
                pad_value=0,
            )
            normalized = self._augmentor.normalize_zero_one(resized)
            tensors.append(normalized[np.newaxis, :, :])

        batch_array = np.stack(tensors, axis=0).astype(np.float32)
        batch_tensor = torch.from_numpy(batch_array).to(self._device)

        with torch.no_grad():
            logits = self._model(batch_tensor)
            probs = torch.softmax(logits, dim=1)
            best_probs, best_indices = torch.max(probs, dim=1)

        characters = [self._charset[int(idx)] for idx in best_indices.cpu().tolist()]
        mean_confidence = float(np.clip(np.mean(best_probs.cpu().tolist()), 0.0, 1.0))
        return ("".join(characters), mean_confidence)

    def _load_weights(self, weights_path: Path) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(f"Character CNN weights not found: {weights_path}")
        checkpoint = torch.load(
            weights_path, map_location=self._device, weights_only=True
        )
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        self._model.load_state_dict(state_dict)
