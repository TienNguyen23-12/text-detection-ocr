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


def resolve_ocr_language(
    preferred: str = "auto",
    tesseract_cmd: str | None = None,
    ocr_backend: Any | None = None,
) -> str:
    requested = preferred.strip()
    if not requested:
        return "eng"
    if requested != "auto" and "+" not in requested and requested == "eng":
        return "eng"

    try:
        backend = ocr_backend if ocr_backend is not None else _load_pytesseract()
        if tesseract_cmd and hasattr(backend, "pytesseract"):
            backend.pytesseract.tesseract_cmd = tesseract_cmd
        available = set(backend.get_languages(config=""))
    except Exception:
        return "eng"

    if requested == "auto":
        if {"vie", "eng"}.issubset(available):
            return "vie+eng"
        return "eng"

    requested_parts = [part.strip() for part in requested.split("+") if part.strip()]
    if requested_parts and all(part in available for part in requested_parts):
        return "+".join(requested_parts)
    if "eng" in available:
        return "eng"
    return requested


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
        min_ocr_height: int = 64,
        border_pad_px: int = 12,
        early_accept_confidence: float = 0.78,
        disable_dictionary: bool = False,
        disable_dawg: bool = False,
    ) -> None:
        if not language.strip():
            raise ValueError("language must be a non-empty string")
        if not 0 <= psm <= 13:
            raise ValueError("psm must be in [0, 13]")
        if not 0 <= oem <= 3:
            raise ValueError("oem must be in [0, 3]")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        if not 0.0 <= early_accept_confidence <= 1.0:
            raise ValueError("early_accept_confidence must be in [0.0, 1.0]")
        if min_ocr_height < 0 or border_pad_px < 0:
            raise ValueError("min_ocr_height and border_pad_px must be >= 0")

        self._language = (
            resolve_ocr_language(
                preferred=language,
                tesseract_cmd=tesseract_cmd,
                ocr_backend=ocr_backend,
            )
            if language.strip() == "auto"
            else language.strip()
        )
        self._psm = psm
        self._oem = oem
        self._min_confidence = min_confidence
        self._tesseract_cmd = tesseract_cmd
        self._ocr_backend = ocr_backend
        self._adaptive_psm = adaptive_psm
        self._min_ocr_height = min_ocr_height
        self._border_pad_px = border_pad_px
        self._early_accept_confidence = early_accept_confidence
        self._disable_dictionary = disable_dictionary or disable_dawg

    @property
    def name(self) -> str:
        return f"tesseract_{self._language}"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        raw_gray = to_grayscale(roi_image)
        height, width = raw_gray.shape[:2]
        prepared = self._prepare_ocr_roi(raw_gray)
        backend = self._resolve_backend()

        best_text = ""
        best_confidence = 0.0

        for candidate_psm in self._select_psm_candidates(height=height, width=width):
            text, confidence = self._run_tesseract_psm(
                prepared=prepared,
                backend=backend,
                psm=candidate_psm,
            )
            if self._is_better_candidate(text, confidence, best_text, best_confidence):
                best_text, best_confidence = text, confidence
            if text and confidence >= self._early_accept_confidence:
                return (text, confidence)

        if not self._adaptive_psm:
            return (best_text, best_confidence)

        if not best_text or best_confidence < 0.70:
            inner_crop = self._extract_inner_crop(raw_gray)
            if inner_crop is not None:
                prepared_inner = self._prepare_ocr_roi(inner_crop)
                for candidate_psm in (7, 6):
                    text, confidence = self._run_tesseract_psm(
                        prepared=prepared_inner,
                        backend=backend,
                        psm=candidate_psm,
                    )
                    if self._is_better_candidate(
                        text, confidence, best_text, best_confidence
                    ):
                        best_text, best_confidence = text, confidence
                    if text and confidence >= self._early_accept_confidence:
                        return (text, confidence)

        if (
            best_confidence < self._early_accept_confidence
            and float(np.ptp(raw_gray)) > 10.0
        ):
            stretched_gray = self._build_stretched_gray_roi(raw_gray)
            prepared_stretched = self._prepare_ocr_roi(stretched_gray)
            text, confidence = self._run_tesseract_psm(
                prepared=prepared_stretched,
                backend=backend,
                psm=self._psm,
                disable_dictionary=True,
            )
            if self._is_better_candidate(text, confidence, best_text, best_confidence):
                best_text, best_confidence = text, confidence
            if text and confidence >= self._early_accept_confidence:
                return (text, confidence)

            if not best_text or best_confidence < 0.72:
                enhanced = self._build_enhanced_roi(raw_gray)
                prepared_enhanced = self._prepare_ocr_roi(enhanced, pad_value=255)
                otsu_psms = (
                    (self._psm, 6) if not best_text and self._psm != 6 else (self._psm,)
                )
                for candidate_psm in otsu_psms:
                    text, confidence = self._run_tesseract_psm(
                        prepared=prepared_enhanced,
                        backend=backend,
                        psm=candidate_psm,
                        disable_dictionary=True,
                    )
                    if self._is_better_candidate(
                        text, confidence, best_text, best_confidence
                    ):
                        best_text, best_confidence = text, confidence
                    if text and confidence >= self._early_accept_confidence:
                        return (text, confidence)

        return (best_text, best_confidence)

    def _is_better_candidate(
        self,
        text: str,
        confidence: float,
        best_text: str,
        best_confidence: float,
    ) -> bool:
        if not text:
            return False
        if not best_text:
            return True
        if confidence > best_confidence + 0.02:
            return True
        if abs(confidence - best_confidence) <= 0.02:
            return len(text) > len(best_text)
        return False

    def _build_stretched_gray_roi(self, gray: np.ndarray) -> np.ndarray:
        source = gray
        if gray.shape[0] < 48:
            source = cv2.GaussianBlur(
                gray,
                (3, 3),
                sigmaX=0.55,
                sigmaY=0.55,
                borderType=cv2.BORDER_REFLECT,
            )
        float_img = source.astype(np.float32)
        low = float(np.percentile(float_img, 2.0))
        high = float(np.percentile(float_img, 98.0))
        if high > low + 1e-3:
            stretched = np.clip((float_img - low) / (high - low) * 255.0, 0.0, 255.0)
        else:
            stretched = float_img
        stretched_u8 = np.rint(stretched).astype(np.uint8)
        edge_pixels = np.concatenate(
            [
                stretched_u8[0, :],
                stretched_u8[-1, :],
                stretched_u8[:, 0],
                stretched_u8[:, -1],
            ]
        )
        if float(np.median(edge_pixels)) < 127.0:
            return cv2.bitwise_not(stretched_u8)
        return stretched_u8

    def _build_enhanced_roi(self, gray: np.ndarray) -> np.ndarray:
        stretched_u8 = self._build_stretched_gray_roi(gray)
        _, binary = cv2.threshold(
            stretched_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )

        height, width = binary.shape[:2]
        band_rows = max(2, int(round(height * 0.14)))
        if width > 16 and height > band_rows * 2:
            for row_idx in (*range(band_rows), *range(height - band_rows, height)):
                dark_fraction = float(np.mean(binary[row_idx, :] < 128))
                if dark_fraction > 0.60:
                    binary[row_idx, :] = 255
        return binary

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

    def _prepare_ocr_roi(
        self, gray: np.ndarray, pad_value: int | None = None
    ) -> np.ndarray:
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
            if pad_value is None:
                edge_pixels = np.concatenate(
                    [prepared[0, :], prepared[-1, :], prepared[:, 0], prepared[:, -1]]
                )
                border_value = int(np.median(edge_pixels))
            else:
                border_value = int(pad_value)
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
        if aspect_ratio < 0.8:
            ordered: tuple[int, ...] = (10, 8, self._psm, 6, 11)
        elif height >= 36 and aspect_ratio < 3.5:
            ordered = (6, 11, self._psm)
        else:
            ordered = (self._psm, 6)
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
        disable_dictionary: bool | None = None,
    ) -> tuple[str, float]:
        config = f"--oem {self._oem} --psm {psm}"
        no_dawg = (
            self._disable_dictionary
            if disable_dictionary is None
            else disable_dictionary
        )
        if no_dawg:
            config = f"{config} -c load_system_dawg=0 -c load_freq_dawg=0"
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
