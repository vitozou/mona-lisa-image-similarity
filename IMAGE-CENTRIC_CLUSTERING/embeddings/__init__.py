"""
Embeddings module for IMAGE-CENTRIC_CLUSTERING pipeline.

Layer 1: Generate image embeddings using CLIP or DINOv2 encoders.
Reuses encoder infrastructure from CO-IMAGE.
"""

from .utils import (
    CLIPImageEncoder,
    DINOv2ImageEncoder,
    ENCODERS,
    get_encoder,
    ShardManager,
)

__all__ = [
    'CLIPImageEncoder',
    'DINOv2ImageEncoder',
    'ENCODERS',
    'get_encoder',
    'ShardManager',
]
