"""
Unified Cross-Modal Similarity Search Module

Single FAISS index containing both image and text embeddings with type tracking.
Supports filtering by match type: image-image, text-text, cross-modal, or all.
"""

from .unified_index import UnifiedCrossModalIndex

__all__ = ["UnifiedCrossModalIndex"]
