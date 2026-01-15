"""
Unified CLIP Embeddings Module

Encodes both images and text into CLIP's shared 768-dimensional embedding space.
Unlike M1/M2 which use separate encoders, M3 uses CLIP for both modalities.
"""

from .clip_unified import UnifiedCLIPEncoder

__all__ = ["UnifiedCLIPEncoder"]
