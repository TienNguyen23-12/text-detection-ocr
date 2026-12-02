import importlib
from typing import Any

import cv2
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
        adaptive_psm: bool = True,
        min_ocr_height: int = 48,
        border_pad_px: int = 8,
    ) -> None:
        if not language.strip():
            raise ValueError("language must be a non-empty string")
        if not 0 <= psm <= 13:
            raise ValueError("psm must be in [0, 13]")
        if not 0 <= oem <= 3:
            raise ValueError("oem must be in [0, 3]")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        if min_ocr_height < 0 or border_pad_px < 0:
            raise ValueError("min_ocr_height and border_pad_px must be >= 0")

        self._language = language.strip()
        self._psm = psm
        self._oem = oem
        self._min_confidence = min_confidence
        self._tesseract_cmd = tesseract_cmd
        self._ocr_backend = ocr_backend
        self._adaptive_psm = adaptive_psm
        self._min_ocr_height = min_ocr_height
        self._border_pad_px = border_pad_px

    @property
    def name(self) -> str:
        return f"tesseract_{self._language}"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        raw_gray = to_grayscale(roi_image)
        height, width = raw_gray.shape[:2]
        prepared = self._prepare_ocr_roi(raw_gray)
        backend = self._resolve_backend()

        for candidate_psm in self._select_psm_candidates(height=height, width=width):
            text, confidence = self._run_tesseract_psm(
                prepared=prepared,
                backend=backend,
                psm=candidate_psm,
            )
            if text:
                return (text, confidence)

        if self._adaptive_psm:
            inner_crop = self._extract_inner_crop(raw_gray)
            if inner_crop is not None:
                prepared_inner = self._prepare_ocr_roi(inner_crop)
                for candidate_psm in (7, 6):
                    text, confidence = self._run_tesseract_psm(
                        prepared=prepared_inner,
                        backend=backend,
                        psm=candidate_psm,
                    )
                    if text:
                        return (text, confidence)
        return ("", 0.0)

    def _extract_inner_crop(self, gray: np.ndarray) -> np.ndarray | None:
        height, width = gray.shape[:2]
        if height < 36 or width < 36:
            return None
        aspect_ratio = width / float(height)
        if not 0.7 <= aspect_ratio <= 1.5:
            return None
        margin_y = int(height * 0.18)
        margin_x = int(width * 0.14)
        y_end = height - margin_y
        x_end = width - margin_x
        if (y_end - margin_y) < 12 or (x_end - margin_x) < 12:
            return None
        return gray[margin_y:y_end, margin_x:x_end]

    def _prepare_ocr_roi(self, gray: np.ndarray) -> np.ndarray:
        prepared = gray
        height, width = prepared.shape[:2]
        if self._min_ocr_height > 0 and height < self._min_ocr_height:
            scale = min(4.0, self._min_ocr_height / float(max(1, height)))
            target_width = max(1, round(width * scale))
            target_height = max(1, round(height * scale))
            prepared = cv2.resize(
                prepared,
                (target_width, target_height),
                interpolation=cv2.INTER_CUBIC,
            )
        if self._border_pad_px > 0:
            edge_pixels = np.concatenate(
                [prepared[0, :], prepared[-1, :], prepared[:, 0], prepared[:, -1]]
            )
            border_value = int(np.median(edge_pixels))
            prepared = cv2.copyMakeBorder(
                prepared,
                self._border_pad_px,
                self._border_pad_px,
                self._border_pad_px,
                self._border_pad_px,
                cv2.BORDER_CONSTANT,
                value=border_value,
            )
        return prepared

    def _select_psm_candidates(self, height: int, width: int) -> tuple[int, ...]:
        if not self._adaptive_psm:
            return (self._psm,)
        aspect_ratio = width / float(max(1, height))
        ordered = (
            (6, 11, self._psm)
            if (height >= 36 and aspect_ratio < 3.5)
            else (self._psm, 6, 11)
        )
        unique: list[int] = []
        for candidate in ordered:
            if candidate not in unique:
                unique.append(candidate)
        return tuple(unique)

    def _run_tesseract_psm(
        self,
        prepared: np.ndarray,
        backend: Any,
        psm: int,
    ) -> tuple[str, float]:
        config = f"--oem {self._oem} --psm {psm}"
        data = backend.image_to_data(
            prepared,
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
