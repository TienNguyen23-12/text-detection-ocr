import cv2
import numpy as np

from src.core.image_utils import to_float32
from src.core.models import BoundingBox

SOLID_WINDOW_SIZE = 41
MIN_SOLID_DENSITY = 0.85
MIN_CODE_ALTERNATIONS = 8.0
MAX_MARGIN_ALTERNATIONS = 1
MARGIN_SEARCH_WIDTH = 20
MIN_INK_CONTRAST = 0.25
MAX_FRAME_THICKNESS = 6
MIN_FRAME_COVERAGE = 0.6
BAR_HEIGHT_RATIO = 0.6
MIN_BAR_INK_RATIO = 0.7
MIN_BAR_COUNT = 20


def remove_matrix_codes(text_mask: np.ndarray, gray: np.ndarray) -> np.ndarray:
    cleaned = text_mask.copy()
    for x, y, width, height in _find_solid_regions(text_mask):
        roi = gray[y : y + height, x : x + width]
        top, bottom, left, right = _trim_to_blank_margins(roi)
        core = roi[top:bottom, left:right]
        if _count_alternations(core, axis=0).mean() < MIN_CODE_ALTERNATIONS:
            continue
        rows = slice(y + top, y + bottom)
        start, stop = _include_side_margins(gray[rows], x + left, x + right)
        cleaned[rows, start:stop] = 0
    return cleaned


def is_barcode(gray: np.ndarray, box: BoundingBox) -> bool:
    roi = gray[box.y_min : box.y_max, box.x_min : box.x_max]
    light = _binarize_otsu(roi)
    return all(_is_striped(mask) for mask in (light, cv2.bitwise_not(light)))


def _find_solid_regions(text_mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    window = (SOLID_WINDOW_SIZE, SOLID_WINDOW_SIZE)
    density = cv2.blur(text_mask, window, borderType=cv2.BORDER_REPLICATE)
    solid_centers = (density >= 255 * MIN_SOLID_DENSITY).astype(np.uint8)
    solid_mask = cv2.dilate(
        solid_centers,
        cv2.getStructuringElement(cv2.MORPH_RECT, window),
        borderType=cv2.BORDER_REPLICATE,
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(solid_mask)
    return [(x, y, width, height) for x, y, width, height, _ in stats[1:].tolist()]


def _trim_to_blank_margins(roi: np.ndarray) -> tuple[int, int, int, int]:
    height, width = roi.shape
    middle_rows = roi[height // 4 : height - height // 4]
    left, right = _find_central_span(_count_alternations(middle_rows, axis=0))
    middle_columns = roi[:, width // 4 : width - width // 4]
    top, bottom = _find_central_span(_count_alternations(middle_columns, axis=1))
    return top, bottom, left, right


def _find_central_span(alternations: np.ndarray) -> tuple[int, int]:
    center = alternations.size // 2
    margins = np.flatnonzero(alternations <= MAX_MARGIN_ALTERNATIONS)
    start = margins[margins < center].max(initial=-1) + 1
    stop = margins[margins > center].min(initial=alternations.size)
    return int(start), int(stop)


def _include_side_margins(
    code_rows: np.ndarray, start: int, stop: int
) -> tuple[int, int]:
    min_ink_step = MIN_INK_CONTRAST * float(np.ptp(code_rows[:, start:stop]))
    left_side = code_rows[:, max(0, start - MARGIN_SEARCH_WIDTH) : start]
    right_side = code_rows[:, stop : stop + MARGIN_SEARCH_WIDTH]
    return (
        start - _measure_margin_width(left_side[:, ::-1], min_ink_step),
        stop + _measure_margin_width(right_side, min_ink_step),
    )


def _measure_margin_width(side: np.ndarray, min_ink_step: float) -> int:
    if side.size == 0:
        return 0
    is_ink = np.abs(to_float32(side) - np.median(side)) >= min_ink_step
    has_ink = is_ink.any(axis=0)
    ink_start = _find_first(has_ink)
    ink_stop = ink_start + _find_first(~has_ink[ink_start:])
    coverage = is_ink[:, ink_start:ink_stop].any(axis=1).mean()
    is_frame = (
        ink_stop < has_ink.size
        and ink_stop - ink_start <= MAX_FRAME_THICKNESS
        and coverage >= MIN_FRAME_COVERAGE
    )
    return ink_stop + _find_first(has_ink[ink_stop:]) if is_frame else ink_start


def _find_first(flags: np.ndarray) -> int:
    return int(np.argmax(flags)) if flags.any() else flags.size


def _count_alternations(roi: np.ndarray, axis: int) -> np.ndarray:
    is_light = _binarize_otsu(roi) > 0
    return np.count_nonzero(np.diff(is_light, axis=axis), axis=axis)


def _is_striped(mask: np.ndarray) -> bool:
    bar_length = max(1, round(mask.shape[0] * BAR_HEIGHT_RATIO))
    bars = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, bar_length)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    bar_ink_ratio = np.count_nonzero(bars) / max(1, np.count_nonzero(mask))
    component_count, _ = cv2.connectedComponents(bars)
    return bar_ink_ratio >= MIN_BAR_INK_RATIO and component_count > MIN_BAR_COUNT


def _binarize_otsu(roi: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary
