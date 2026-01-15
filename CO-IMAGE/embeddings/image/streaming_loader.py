"""
Streaming Shard Loader for Memory-Efficient Embedding Access.

Provides StreamingShardLoader class for loading embeddings on-demand
with time window filtering and memory-mapped arrays.

This enables processing large datasets (500K+ images) without loading
all embeddings into memory at once.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Iterator, Tuple, Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


class StreamingShardLoader:
    """
    Memory-efficient loader for sharded embeddings.

    Features:
    - Memory-mapped numpy arrays (data loaded on-demand, not all at once)
    - Time window filtering (only load shards that overlap with query window)
    - Lazy loading (shards loaded when accessed, not at initialization)

    Memory usage:
    - Without streaming: ~1.5GB for 500K images (768 dim * 4 bytes * 500K)
    - With streaming (48hr window, 5K/day): ~30MB (768 dim * 4 bytes * 10K)
    """

    def __init__(
        self,
        embeddings_dir: Path,
        use_mmap: bool = True
    ):
        """
        Initialize streaming shard loader.

        Args:
            embeddings_dir: Directory containing embedding shards
            use_mmap: Use memory-mapped arrays (default: True, recommended)
        """
        self.embeddings_dir = Path(embeddings_dir)
        self.use_mmap = use_mmap
        self._manifest = None
        self._index = None

    @property
    def manifest(self) -> pd.DataFrame:
        """Lazy-load shard manifest."""
        if self._manifest is None:
            manifest_path = self.embeddings_dir / "shard_manifest.parquet"
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"Shard manifest not found: {manifest_path}. "
                    f"Run embedding generation first."
                )
            self._manifest = pd.read_parquet(manifest_path)
            # Ensure timestamp columns are datetime
            for col in ['min_timestamp', 'max_timestamp']:
                if col in self._manifest.columns:
                    self._manifest[col] = pd.to_datetime(self._manifest[col])
            logger.info(f"Loaded shard manifest with {len(self._manifest)} shards")
        return self._manifest

    @property
    def index(self) -> pd.DataFrame:
        """Lazy-load media_id to shard mapping index."""
        if self._index is None:
            index_path = self.embeddings_dir / "index.parquet"
            if index_path.exists():
                self._index = pd.read_parquet(index_path)
        return self._index

    def get_shards_in_window(
        self,
        start_time: pd.Timestamp,
        end_time: pd.Timestamp
    ) -> List[Dict]:
        """
        Get list of shards that overlap with the time window.

        Args:
            start_time: Window start timestamp
            end_time: Window end timestamp

        Returns:
            List of shard info dicts with file paths and metadata
        """
        overlapping = []

        for _, row in self.manifest.iterrows():
            shard_min = row.get('min_timestamp')
            shard_max = row.get('max_timestamp')

            # Skip if no timestamp info (fall back to loading all)
            if pd.isna(shard_min) or pd.isna(shard_max):
                overlapping.append(row.to_dict())
                continue

            # Check if shard overlaps with window
            # Overlap: shard_max >= start_time AND shard_min <= end_time
            if shard_max >= start_time and shard_min <= end_time:
                overlapping.append(row.to_dict())

        logger.debug(
            f"Found {len(overlapping)}/{len(self.manifest)} shards "
            f"overlapping window [{start_time}, {end_time}]"
        )
        return overlapping

    def iter_shards_in_window(
        self,
        start_time: pd.Timestamp,
        end_time: pd.Timestamp
    ) -> Iterator[Tuple[np.ndarray, pd.DataFrame]]:
        """
        Iterate over shards that overlap with the time window.

        Yields embeddings and metadata for each shard, memory-mapped
        to avoid loading all data into RAM.

        Args:
            start_time: Window start timestamp
            end_time: Window end timestamp

        Yields:
            Tuple of (embeddings_array, metadata_dataframe) for each shard
        """
        shards = self.get_shards_in_window(start_time, end_time)

        for shard_info in shards:
            emb_file = shard_info.get('embeddings_file')
            meta_file = shard_info.get('metadata_file')

            if not emb_file or not meta_file:
                continue

            emb_path = self.embeddings_dir / emb_file
            meta_path = self.embeddings_dir / meta_file

            if not emb_path.exists() or not meta_path.exists():
                logger.warning(f"Shard files not found: {emb_file}, {meta_file}")
                continue

            # Load embeddings (memory-mapped if enabled)
            mmap_mode = 'r' if self.use_mmap else None
            embeddings = np.load(emb_path, mmap_mode=mmap_mode)

            # Load metadata
            metadata = pd.read_parquet(meta_path)

            yield embeddings, metadata

    def get_window_data(
        self,
        center_time: pd.Timestamp,
        window_hours: int = 48
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Get all embeddings and metadata within a time window.

        Loads only shards that overlap with the window, then filters
        to exact timestamp range.

        Args:
            center_time: Center/end of the time window
            window_hours: Window size in hours (default: 48)

        Returns:
            Tuple of (embeddings_array, metadata_dataframe) for window
        """
        start_time = center_time - pd.Timedelta(hours=window_hours)

        embeddings_list = []
        metadata_list = []

        for emb, meta in self.iter_shards_in_window(start_time, center_time):
            # Ensure timestamp column is datetime
            if 'timestamp_utc' in meta.columns:
                meta['timestamp_utc'] = pd.to_datetime(meta['timestamp_utc'])

                # Filter to exact window
                mask = (meta['timestamp_utc'] >= start_time) & \
                       (meta['timestamp_utc'] < center_time)

                if mask.any():
                    # For memory-mapped arrays, we need to copy the filtered data
                    filtered_emb = np.array(emb[mask.values])
                    filtered_meta = meta[mask].copy()

                    embeddings_list.append(filtered_emb)
                    metadata_list.append(filtered_meta)
            else:
                # No timestamp column - include all
                embeddings_list.append(np.array(emb))
                metadata_list.append(meta.copy())

        if not embeddings_list:
            # Return empty arrays with correct shape
            return np.array([]).reshape(0, 768), pd.DataFrame()

        # Concatenate all shards
        all_embeddings = np.vstack(embeddings_list)
        all_metadata = pd.concat(metadata_list, ignore_index=True)

        logger.info(
            f"Loaded {len(all_embeddings)} embeddings from "
            f"{len(embeddings_list)} shards for {window_hours}h window"
        )

        return all_embeddings, all_metadata

    def get_all_data(self) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Load all embeddings and metadata.

        Warning: For large datasets, use iter_shards_in_window() or
        get_window_data() instead to limit memory usage.

        Returns:
            Tuple of (all_embeddings, all_metadata)
        """
        embeddings_list = []
        metadata_list = []

        for _, row in self.manifest.iterrows():
            emb_file = row.get('embeddings_file')
            meta_file = row.get('metadata_file')

            if not emb_file or not meta_file:
                continue

            emb_path = self.embeddings_dir / emb_file
            meta_path = self.embeddings_dir / meta_file

            if not emb_path.exists() or not meta_path.exists():
                continue

            # Load without mmap for full load (we need all data anyway)
            embeddings = np.load(emb_path)
            metadata = pd.read_parquet(meta_path)

            embeddings_list.append(embeddings)
            metadata_list.append(metadata)

        if not embeddings_list:
            return np.array([]).reshape(0, 768), pd.DataFrame()

        all_embeddings = np.vstack(embeddings_list)
        all_metadata = pd.concat(metadata_list, ignore_index=True)

        logger.info(f"Loaded all {len(all_embeddings)} embeddings from {len(embeddings_list)} shards")
        return all_embeddings, all_metadata

    def estimate_memory_usage(
        self,
        start_time: Optional[pd.Timestamp] = None,
        end_time: Optional[pd.Timestamp] = None,
        embedding_dim: int = 768
    ) -> Dict[str, float]:
        """
        Estimate memory usage for loading data.

        Args:
            start_time: Optional window start (None for all data)
            end_time: Optional window end (None for all data)
            embedding_dim: Embedding dimension (default: 768)

        Returns:
            Dict with memory estimates in MB
        """
        if start_time is not None and end_time is not None:
            shards = self.get_shards_in_window(start_time, end_time)
        else:
            shards = self.manifest.to_dict('records')

        total_vectors = sum(s.get('count', 0) for s in shards)

        # Memory estimates
        embedding_bytes = total_vectors * embedding_dim * 4  # float32
        metadata_bytes = total_vectors * 200  # Rough estimate per row

        return {
            'vectors': total_vectors,
            'embeddings_mb': embedding_bytes / (1024 * 1024),
            'metadata_mb': metadata_bytes / (1024 * 1024),
            'total_mb': (embedding_bytes + metadata_bytes) / (1024 * 1024),
            'mmap_mode': self.use_mmap
        }


__all__ = ['StreamingShardLoader']
