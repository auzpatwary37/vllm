# Vendored from transformers main — gemma4_unified is absent in transformers
# 5.8.0. The Gemma4UnifiedProcessor builds sub-processors (audio feature
# extractor / image processor / video processor) by name string from the
# weight dir""s processor_config.json, so they must be registered into
# transformers' auto-registries before ProcessorMixin.from_pretrained runs.
from transformers import (
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoProcessor,
    AutoVideoProcessor,
)

from .feature_extraction_gemma4_unified import Gemma4UnifiedAudioFeatureExtractor
from .image_processing_gemma4_unified import Gemma4UnifiedImageProcessor
from .processing_gemma4_unified import Gemma4UnifiedProcessor
from .video_processing_gemma4_unified import Gemma4UnifiedVideoProcessor

# Register by class name so AutoX.from_pretrained() resolves the *_type strings
# in processor_config.json. exist_ok-style guard via try/except for idempotency.
for _auto, _cls in (
    (AutoImageProcessor, Gemma4UnifiedImageProcessor),
    (AutoFeatureExtractor, Gemma4UnifiedAudioFeatureExtractor),
    (AutoVideoProcessor, Gemma4UnifiedVideoProcessor),
):
    try:
        _auto.register("gemma4_unified", _cls, exist_ok=True)
    except Exception:
        pass

try:
    AutoProcessor.register("gemma4_unified", Gemma4UnifiedProcessor, exist_ok=True)
except Exception:
    pass

__all__ = [
    "Gemma4UnifiedProcessor",
    "Gemma4UnifiedImageProcessor",
    "Gemma4UnifiedAudioFeatureExtractor",
    "Gemma4UnifiedVideoProcessor",
]
