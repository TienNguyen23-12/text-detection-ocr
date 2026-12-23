from src.detection.classical import (
    ClassicalMorphologyTextDetector,
    build_text_proposal_detector,
)
from src.detection.east_pretrained import OpenCVEastTextDetector
from src.detection.text_region_cnn import HybridCNNTextDetector, TextRegionCNN

__all__ = [
    "ClassicalMorphologyTextDetector",
    "HybridCNNTextDetector",
    "OpenCVEastTextDetector",
    "TextRegionCNN",
    "build_text_proposal_detector",
]
