from src.core.interfaces import BasePreprocessor
from src.preprocessing.contrast import ClaheContrastPreprocessor
from src.preprocessing.geometry import DeskewPreprocessor
from src.preprocessing.restoration import AdaptiveBlurSharpnessPreprocessor

DEFAULT_OCR_SKIP_STAGES: tuple[str, ...] = ("adaptive_restore", "clahe")


def build_default_dip_preprocessors() -> list[BasePreprocessor]:
    return [
        DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0),
        AdaptiveBlurSharpnessPreprocessor(
            blur_laplacian_threshold=160.0,
            deblur_sigma=1.0,
            deblur_weight_k=0.85,
        ),
        ClaheContrastPreprocessor(clip_limit=1.5, tile_grid_size=(8, 8)),
    ]
