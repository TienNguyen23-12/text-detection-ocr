import importlib
from typing import Any

import numpy as np

from src.core.image_utils import to_grayscale
from src.core.interfaces import BaseTextRecognizer


def _load_pytesseract() -> Any:
    try:
        return importlib.import_module("pytesseract")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pytesseract is required for TesseractTextRecognizer"
        ) from exc


class TesseractTextRecognizer(BaseTextRecognizer):
    def __init__(
        self,
        language: str = "eng",
        psm: int = 7,
        oem: int = 3,
        min_confidence: float = 0.0,
        tesseract_cmd: str | None = None,
        ocr_backend: Any | None = None,
    ) -> None:
        if not language.strip():
            raise ValueError("language must be a non-empty string")
        if not 0 <= psm <= 13:
            raise ValueError("psm must be in [0, 13]")
        if not 0 <= oem <= 3:
            raise ValueError("oem must be in [0, 3]")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")

        self._language = language.strip()
        self._psm = psm
        self._oem = oem
        self._min_confidence = min_confidence
        self._tesseract_cmd = tesseract_cmd
        self._ocr_backend = ocr_backend

    @property
    def name(self) -> str:
        return f"tesseract_{self._language}"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        gray = to_grayscale(roi_image)
        backend = self._resolve_backend()
        config = f"--oem {self._oem} --psm {self._psm}"
        data = backend.image_to_data(
            gray,
            lang=self._language,
            config=config,
            output_type=backend.Output.DICT,
        )

        words: list[str] = []
        confidences: list[float] = []
        min_conf_percent = self._min_confidence * 100.0

        for raw_text, raw_conf in zip(
            data.get("text", []), data.get("conf", []), strict=False
        ):
            token = str(raw_text).strip()
            if not token:
                continue
            try:
                conf_percent = float(raw_conf)
            except (TypeError, ValueError):
                continue
            if conf_percent < 0.0 or conf_percent < min_conf_percent:
                continue
            words.append(token)
            confidences.append(conf_percent)

        if not words:
            return ("", 0.0)

        mean_confidence = float(np.clip(np.mean(confidences) / 100.0, 0.0, 1.0))
        return (" ".join(words), mean_confidence)

    def _resolve_backend(self) -> Any:
        backend = (
            self._ocr_backend if self._ocr_backend is not None else _load_pytesseract()
        )
        if self._tesseract_cmd and hasattr(backend, "pytesseract"):
            backend.pytesseract.tesseract_cmd = self._tesseract_cmd
        return backend
