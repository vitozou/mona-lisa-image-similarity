"""
Utility functions for DIRECT_PAIRWISE similarity search.

Imports and re-exports components from CO-IMAGE using importlib
(required because CO-IMAGE has a hyphen in the name).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# Project root (parent of DIRECT_PAIRWISE)
_project_root = Path(__file__).parent.parent.parent
_coimage_path = _project_root / "CO-IMAGE"


def _load_module(module_name: str, file_path: Path):
    """Load a Python module from file path."""
    if not file_path.exists():
        raise FileNotFoundError(f"Module not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Load FlatIP indexer
_flatip_indexer_path = _coimage_path / "similarity_search" / "FAISS_FlatIP" / "indexer.py"
_flatip_module = _load_module("flatip_indexer", _flatip_indexer_path)
FlatIPIndexer = _flatip_module.FlatIPIndexer


# Load FlatIP utilities
_flatip_utils_path = _coimage_path / "similarity_search" / "FAISS_FlatIP" / "utils.py"
_flatip_utils_module = _load_module("flatip_utils", _flatip_utils_path)
add_date_key = _flatip_utils_module.add_date_key
group_by_date = _flatip_utils_module.group_by_date
deduplicate_image_pairs = _flatip_utils_module.deduplicate_image_pairs


def load_embeddings_and_metadata(embeddings_dir: Path):
    """
    Load all sharded embeddings and metadata.

    Args:
        embeddings_dir: Directory containing embeddings and shard_manifest.parquet

    Returns:
        Tuple of (embeddings array, metadata DataFrame)
    """
    import logging
    logger = logging.getLogger(__name__)

    # Load shard manifest
    manifest_path = embeddings_dir / "shard_manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"shard_manifest.parquet not found in {embeddings_dir}. "
            "Run embedding generation first."
        )

    manifest = pd.read_parquet(manifest_path)

    all_embeddings = []
    all_metadata = []

    for _, row in manifest.iterrows():
        emb_file = embeddings_dir / row['embeddings_file']
        meta_file = embeddings_dir / row['metadata_file']

        if not emb_file.exists() or not meta_file.exists():
            logger.warning(f"Shard files missing: {emb_file} or {meta_file}")
            continue

        embeddings = np.load(emb_file).astype(np.float32)
        metadata = pd.read_parquet(meta_file)

        all_embeddings.append(embeddings)
        all_metadata.append(metadata)

    if not all_embeddings:
        raise ValueError("No embeddings found in directory")

    embeddings = np.vstack(all_embeddings)
    metadata = pd.concat(all_metadata, ignore_index=True)

    # Ensure timestamp is datetime
    metadata['timestamp_utc'] = pd.to_datetime(metadata['timestamp_utc'])

    # Use media_id as image_id if image_id doesn't exist
    if 'image_id' not in metadata.columns and 'media_id' in metadata.columns:
        # Convert media_id hash to int64 for FAISS
        metadata['image_id'] = pd.factorize(metadata['media_id'])[0].astype(np.int64)

    logger.info(f"Loaded {len(embeddings)} embeddings from {len(manifest)} shards")
    return embeddings, metadata


__all__ = [
    # FAISS Indexer
    'FlatIPIndexer',
    # Utilities
    'add_date_key',
    'group_by_date',
    'deduplicate_image_pairs',
    'load_embeddings_and_metadata',
]
