"""
Similarity search module for DIRECT_PAIRWISE pipeline.

Layer 2: Find similar image pairs using FAISS FlatIP.
Reuses FAISS infrastructure from CO-IMAGE.
Outputs image-level pairs (no user graph building).
"""

from .utils import (
    FlatIPIndexer,
    add_date_key,
    group_by_date,
    deduplicate_image_pairs,
    load_embeddings_and_metadata,
)

__all__ = [
    'FlatIPIndexer',
    'add_date_key',
    'group_by_date',
    'deduplicate_image_pairs',
    'load_embeddings_and_metadata',
]
