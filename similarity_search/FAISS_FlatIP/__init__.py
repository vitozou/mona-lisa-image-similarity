"""
FAISS FlatIP similarity search implementation.

Provides window-first similarity search using FAISS FlatIP index.
"""

from .indexer import WindowIndexer
from .utils import (
    find_shards_in_time_range,
    load_shard,
    partition_into_windows,
    filter_by_time_window,
    deduplicate_edges
)

__all__ = [
    'WindowIndexer',
    'find_shards_in_time_range',
    'load_shard',
    'partition_into_windows',
    'filter_by_time_window',
    'deduplicate_edges'
]

