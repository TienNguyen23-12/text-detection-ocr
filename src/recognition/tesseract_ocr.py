import importlib
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.image_utils import ensure_uint8, to_grayscale
from src.core.interfaces import BaseTextRecognizer

DEFAULT_TESSDATA_DIRS: tuple[Path, ...] = (
    Path("data/models/tessdata"),
    Path("outputs/tessdata"),
)


def resolve_default_tessdata_dir(
    language: str = "eng",
    candidates: tuple[Path, ...] = DEFAULT_TESSDATA_DIRS,
) -> Path | None:
    lang = language.strip().lower() or "eng"
    for candidate in candidates:
        if (candidate / f"{lang}.traineddata").is_file():
            return candidate
    return None


def _load_pytesseract() -> Any:
    try:
        return importlib.import_module("pytesseract")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pytesseract is required for TesseractTextRecognizer"
        ) from exc


def resolve_ocr_language(
    preferred: str = "eng",
    tesseract_cmd: str | None = None,
    ocr_backend: Any | None = None,
) -> str:
    requested = preferred.strip().lower()
    if not requested or requested in ("auto", "eng"):
        return "eng"

    try:
        backend = ocr_backend if ocr_backend is not None else _load_pytesseract()
        if tesseract_cmd and hasattr(backend, "pytesseract"):
            backend.pytesseract.tesseract_cmd = tesseract_cmd
        available = set(backend.get_languages(config=""))
        if "eng" in available:
            return "eng"
    except Exception:
        return "eng"

    return "eng"


class TesseractTextRecognizer(BaseTextRecognizer):
    _EDGE_ARTIFACT_CHARS: str = "|~_"

    def __init__(
        self,
        language: str = "eng",
        psm: int = 7,
        oem: int = 3,
        min_confidence: float = 0.0,
        tesseract_cmd: str | None = None,
        ocr_backend: Any | None = None,
        adaptive_psm: bool = True,
        min_ocr_height: int = 56,
        border_pad_px: int = 14,
        early_accept_confidence: float = 0.86,
        disable_dictionary: bool = False,
        disable_dawg: bool = False,
        user_defined_dpi: int = 300,
        preserve_interword_spaces: bool = True,
        tessdata_dir: str | Path | None = None,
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
        if user_defined_dpi < 0:
            raise ValueError("user_defined_dpi must be >= 0")

        self._language = resolve_ocr_language(
            preferred=language,
            tesseract_cmd=tesseract_cmd,
            ocr_backend=ocr_backend,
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
        self._user_defined_dpi = user_defined_dpi
        self._preserve_interword_spaces = preserve_interword_spaces
        if tessdata_dir is not None:
            resolved_tessdata = Path(tessdata_dir).resolve()
            if not resolved_tessdata.is_dir():
                raise FileNotFoundError(f"Tessdata directory not found: {tessdata_dir}")
            self._tessdata_dir: Path | None = resolved_tessdata
        elif ocr_backend is None:
            found_tessdata = resolve_default_tessdata_dir(self._language)
            self._tessdata_dir = (
                found_tessdata.resolve() if found_tessdata is not None else None
            )
        else:
            self._tessdata_dir = None

    @property
    def name(self) -> str:
        return f"tesseract_{self._language}"

    @property
    def tessdata_dir(self) -> Path | None:
        return self._tessdata_dir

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
            if self._should_early_accept(text, confidence):
                return (text, confidence)

        if not self._adaptive_psm:
            return (best_text, best_confidence)

        if not best_text or best_confidence < 0.72:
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
                    if self._should_early_accept(text, confidence):
                        return (text, confidence)

        if (
            not self._should_early_accept(best_text, best_confidence)
            and float(np.ptp(raw_gray)) > 10.0
        ):
            stretched_gray = self._build_stretched_gray_roi(raw_gray)
            prepared_stretched = self._prepare_ocr_roi(stretched_gray, pad_value=255)
            text, confidence = self._run_tesseract_psm(
                prepared=prepared_stretched,
                backend=backend,
                psm=self._psm,
                disable_dictionary=True,
            )
            if self._is_better_candidate(text, confidence, best_text, best_confidence):
                best_text, best_confidence = text, confidence
            if self._should_early_accept(text, confidence):
                return (text, confidence)

            if not best_text or best_confidence < 0.78:
                otsu_enhanced = self._build_enhanced_roi(raw_gray)
                adaptive_enhanced = self._build_adaptive_enhanced_roi(raw_gray)
                binary_candidates = (
                    (otsu_enhanced, self._psm),
                    (adaptive_enhanced, self._psm),
                )
                if not best_text and self._psm != 6:
                    binary_candidates = (
                        (otsu_enhanced, self._psm),
                        (otsu_enhanced, 6),
                        (adaptive_enhanced, self._psm),
                        (adaptive_enhanced, 6),
                    )
                for binary_roi, candidate_psm in binary_candidates:
                    prepared_enhanced = self._prepare_ocr_roi(binary_roi, pad_value=255)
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
                    if self._should_early_accept(text, confidence):
                        return (text, confidence)

                if not best_text or best_confidence < 0.72:
                    dot_bridged = self._build_dot_bridged_roi(raw_gray)
                    prepared_bridged = self._prepare_ocr_roi(dot_bridged, pad_value=255)
                    text, confidence = self._run_tesseract_psm(
                        prepared=prepared_bridged,
                        backend=backend,
                        psm=self._psm,
                        disable_dictionary=True,
                    )
                    if self._is_better_candidate(
                        text, confidence, best_text, best_confidence
                    ):
                        best_text, best_confidence = text, confidence
                    if self._should_early_accept(text, confidence):
                        return (text, confidence)

        return (best_text, best_confidence)

    def _should_early_accept(self, text: str, confidence: float) -> bool:
        if not text:
            return False
        non_space = [ch for ch in text if not ch.isspace()]
        if not non_space:
            return False
        alnum_count = sum(1 for ch in non_space if ch.isalnum())
        if alnum_count == 0:
            return False
        if len(non_space) == 1:
            return confidence >= max(self._early_accept_confidence, 0.94)
        if len(non_space) >= 4 and (alnum_count / float(len(non_space))) >= 0.5:
            return confidence >= min(self._early_accept_confidence, 0.78)
        return confidence >= self._early_accept_confidence

    def _score_candidate(self, text: str, confidence: float) -> float:
        if not text:
            return -1.0
        non_space = [ch for ch in text if not ch.isspace()]
        if not non_space:
            return -1.0
        alnum_ratio = sum(1 for ch in non_space if ch.isalnum()) / float(len(non_space))
        length_bonus = 0.03 if len(non_space) >= 2 else 0.0
        return confidence + (0.08 * alnum_ratio) + length_bonus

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
        cand_score = self._score_candidate(text, confidence)
        best_score = self._score_candidate(best_text, best_confidence)
        if cand_score > best_score + 0.015:
            return True
        if abs(cand_score - best_score) <= 0.015:
            return len(text) > len(best_text)
        return False

    def _normalize_polarity(self, gray: np.ndarray) -> np.ndarray:
        if float(np.ptp(gray)) <= 10.0:
            return gray
        edge_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        if float(np.median(edge_pixels)) < 127.0:
            return cv2.bitwise_not(gray)
        return gray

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
        stretched_u8 = ensure_uint8(stretched)
        return self._normalize_polarity(stretched_u8)

    def _trim_edge_bars(self, binary: np.ndarray) -> np.ndarray:
        cleaned = binary.copy()
        height, width = cleaned.shape[:2]
        band_rows = max(2, int(round(height * 0.14)))
        if width > 16 and height > band_rows * 2:
            for row_idx in (*range(band_rows), *range(height - band_rows, height)):
                dark_fraction = float(np.mean(cleaned[row_idx, :] < 128))
                if dark_fraction > 0.60:
                    cleaned[row_idx, :] = 255
        return cleaned

    def _build_enhanced_roi(self, gray: np.ndarray) -> np.ndarray:
        stretched_u8 = self._build_stretched_gray_roi(gray)
        _, binary = cv2.threshold(
            stretched_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        return self._trim_edge_bars(ensure_uint8(binary))

    def _build_dot_bridged_roi(self, gray: np.ndarray) -> np.ndarray:
        stretched_u8 = self._build_stretched_gray_roi(gray)
        height, width = stretched_u8.shape[:2]
        target_height = self._min_ocr_height if self._min_ocr_height > 0 else 56
        if height < target_height:
            scale = min(3.0, target_height / float(max(1, height)))
            upscaled = cv2.resize(
                stretched_u8,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            upscaled = stretched_u8
        _, binary = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        bridged = cv2.erode(binary, kernel, borderType=cv2.BORDER_REPLICATE)
        return self._trim_edge_bars(ensure_uint8(bridged))

    def _build_adaptive_enhanced_roi(self, gray: np.ndarray) -> np.ndarray:
        stretched_u8 = self._build_stretched_gray_roi(gray)
        height, width = stretched_u8.shape[:2]
        raw_block = max(11, min(41, min(height, width) // 2))
        block_size = raw_block if raw_block % 2 == 1 else raw_block + 1
        binary = cv2.adaptiveThreshold(
            stretched_u8,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            8.0,
        )
        return self._trim_edge_bars(ensure_uint8(binary))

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
        prepared = self._normalize_polarity(gray)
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

    def _clean_ocr_token(self, token: str) -> str:
        stripped = token.strip()
        if not stripped:
            return ""
        trimmed = stripped.strip(self._EDGE_ARTIFACT_CHARS)
        if not trimmed:
            return ""
        return trimmed

    def _run_tesseract_psm(
        self,
        prepared: np.ndarray,
        backend: Any,
        psm: int,
        disable_dictionary: bool | None = None,
    ) -> tuple[str, float]:
        config_parts = [f"--oem {self._oem} --psm {psm}"]
        if self._user_defined_dpi > 0:
            config_parts.append(f"-c user_defined_dpi={self._user_defined_dpi}")
        if self._preserve_interword_spaces:
            config_parts.append("-c preserve_interword_spaces=1")
        no_dawg = (
            self._disable_dictionary
            if disable_dictionary is None
            else disable_dictionary
        )
        if no_dawg:
            config_parts.append("-c load_system_dawg=0 -c load_freq_dawg=0")
        config = " ".join(config_parts)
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
            token = self._clean_ocr_token(str(raw_text))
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
        return (self._postprocess_ocr_text(" ".join(words)), mean_confidence)

    def _postprocess_ocr_text(self, text: str) -> str:
        cleaned = re.sub(r"(?<=\d),\s+(?=\d{2,3}\b)", ",", text)
        cleaned = re.sub(r"(?<=\d)\.\s+(?=\d{2,3}\b)", ".", cleaned)
        cleaned = re.sub(r"(?<=\d,\d{3}),(?=\d{2}\b)", ".", cleaned)
        cleaned = re.sub(
            r"\bVAT([O0oI1l]{1,2})[%X]",
            lambda match: (
                "VAT"
                + match.group(1)
                .replace("O", "0")
                .replace("o", "0")
                .replace("I", "1")
                .replace("l", "1")
                + "%"
            ),
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"(?<=\d)[Oo](?=[\d%.,])", "0", cleaned)
        cleaned = re.sub(r"(?<=[\d.,])[Oo](?=[\d%])", "0", cleaned)
        cleaned = re.sub(
            r"\b(www)\.\s+(?=[a-z0-9-])", r"\1.", cleaned, flags=re.IGNORECASE
        )
        cleaned = re.sub(
            r"(?<=[a-z0-9-])(?:\s+\.\s*|\s*\.\s+)(?=(?:com|vn|net|org|edu)\b)",
            ".",
            cleaned,
            flags=re.IGNORECASE,
        )
        if cleaned.startswith("‘") and "’" not in cleaned:
            cleaned = cleaned.lstrip("‘").strip()
        return cleaned

    def _resolve_backend(self) -> Any:
        if self._ocr_backend is None:
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
            if self._tessdata_dir is not None:
                os.environ["TESSDATA_PREFIX"] = str(self._tessdata_dir)
        backend = (
            self._ocr_backend if self._ocr_backend is not None else _load_pytesseract()
        )
        if self._tesseract_cmd and hasattr(backend, "pytesseract"):
            backend.pytesseract.tesseract_cmd = self._tesseract_cmd
        return backend
