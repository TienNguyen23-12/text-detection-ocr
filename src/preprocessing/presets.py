from src.core.interfaces import BasePreprocessor
from src.preprocessing.contrast import (
    ClaheContrastPreprocessor,
    FlatFieldPreprocessor,
)
from src.preprocessing.geometry import DeskewPreprocessor, ResizeLongSidePreprocessor
from src.preprocessing.restoration import AdaptiveBlurSharpnessPreprocessor

DEFAULT_OCR_SKIP_STAGES: tuple[str, ...] = ("adaptive_restore", "clahe")


def build_default_dip_preprocessors() -> list[BasePreprocessor]:
    return [
        ResizeLongSidePreprocessor(max_long_side=1200, min_long_side=640),
        DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0),
        FlatFieldPreprocessor(min_unevenness=0.5),
        AdaptiveBlurSharpnessPreprocessor(
            blur_sharpness_threshold=0.2,
            deblur_sigma=1.0,
            deblur_weight_k=0.85,
            gaussian_noise_sigma_threshold=2.0,
            gaussian_denoise_sigma=0.5,
        ),
        ClaheContrastPreprocessor(
            clip_limit=1.5, tile_grid_size=(8, 8), skip_local_dynamic_range=85.0
        ),
    ]
