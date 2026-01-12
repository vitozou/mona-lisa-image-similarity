"""
Shard Manager for Text Embeddings

Handles sharding of text embeddings (.npy files) and metadata (.parquet files)
with index tracking for fast lookups. Based on CO-IMAGE shard manager pattern.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Iterator, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class TextShardManager:
    """
    Manages sharded storage of text embeddings and metadata.

    Stores embeddings as float32 .npy files and metadata as .parquet files,
    with configurable shard size (by count).
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        shard_size: int = 10000,
        embedding_dim: Optional[int] = None
    ):
        """
        Initialize text shard manager.

        Args:
            output_dir: Directory to store shards
            shard_size: Number of embeddings per shard (default: 10000)
            embedding_dim: Dimension of embeddings (auto-detected if None)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.shard_size = shard_size
        self.embedding_dim = embedding_dim

        # Track current shard state
        self.current_shard_id = 0
        self.current_shard_count = 0
        self.current_embeddings = []
        self.current_metadata = []

        # Index mapping: post_id -> (shard_id, embedding_idx)
        self.index: Dict[str, Tuple[int, int]] = {}

        # Load existing shards if they exist
        self._load_existing_shards()

    def _load_existing_shards(self):
        """Load existing shards and rebuild index."""
        # Find all existing embedding shards
        embedding_files = sorted(self.output_dir.glob("text_embeddings_*.npy"))

        if not embedding_files:
            logger.info("No existing text shards found, starting fresh")
            return

        # Determine the last shard ID
        if embedding_files:
            last_file = embedding_files[-1]
            try:
                self.current_shard_id = int(last_file.stem.split('_')[-1])
            except (IndexError, ValueError):
                logger.warning(f"Could not parse shard ID from {last_file}, starting from 0")
                self.current_shard_id = 0

        # Load index if it exists
        index_path = self.output_dir / "text_index.parquet"
        if index_path.exists():
            try:
                index_df = pd.read_parquet(index_path)
                for _, row in index_df.iterrows():
                    self.index[row['post_id']] = (row['shard_id'], row['embedding_idx'])
                logger.info(f"Loaded text index with {len(self.index)} entries")
            except Exception as e:
                logger.warning(f"Failed to load text index: {e}")

        # Load metadata from last shard to determine current count
        metadata_files = sorted(self.output_dir.glob("text_metadata_*.parquet"))
        if metadata_files:
            last_metadata = metadata_files[-1]
            try:
                last_df = pd.read_parquet(last_metadata)
                self.current_shard_count = len(last_df)

                # If last shard is full, move to next shard
                if self.current_shard_count >= self.shard_size:
                    self.current_shard_id += 1
                    self.current_shard_count = 0
                    logger.info(f"Last shard was full, starting new shard {self.current_shard_id}")
            except Exception as e:
                logger.warning(f"Failed to load last metadata shard: {e}")

        # Auto-detect embedding dimension from first shard if not provided
        if self.embedding_dim is None and embedding_files:
            try:
                first_embeddings = np.load(embedding_files[0])
                self.embedding_dim = first_embeddings.shape[1]
                logger.info(f"Auto-detected text embedding dimension: {self.embedding_dim}")
            except Exception as e:
                logger.warning(f"Failed to auto-detect embedding dimension: {e}")

    def _flush_current_shard(self):
        """Write current shard to disk and reset buffers."""
        if not self.current_embeddings:
            return

        # Convert to numpy arrays
        embeddings_array = np.vstack(self.current_embeddings).astype(np.float32)

        # Write embeddings
        embeddings_path = self.output_dir / f"text_embeddings_{self.current_shard_id:04d}.npy"
        np.save(embeddings_path, embeddings_array)
        logger.info(f"Wrote text embeddings shard {self.current_shard_id}: {embeddings_array.shape}")

        # Write metadata
        metadata_df = pd.DataFrame(self.current_metadata)
        metadata_path = self.output_dir / f"text_metadata_{self.current_shard_id:04d}.parquet"
        metadata_df.to_parquet(metadata_path, index=False)
        logger.info(f"Wrote text metadata shard {self.current_shard_id}: {len(metadata_df)} records")

        # Update index
        for i, meta in enumerate(self.current_metadata):
            self.index[meta['post_id']] = (self.current_shard_id, i)

        # Save index
        self._save_index()

        # Reset buffers
        self.current_embeddings = []
        self.current_metadata = []
        self.current_shard_count = 0
        self.current_shard_id += 1

    def _save_index(self):
        """Save index to disk."""
        if not self.index:
            return

        index_data = [
            {
                'post_id': post_id,
                'shard_id': shard_id,
                'embedding_idx': embedding_idx
            }
            for post_id, (shard_id, embedding_idx) in self.index.items()
        ]

        index_df = pd.DataFrame(index_data)
        index_path = self.output_dir / "text_index.parquet"
        index_df.to_parquet(index_path, index=False)

    def _save_manifest(self):
        """
        Save shard manifest with metadata for efficient querying.

        Creates text_shard_manifest.parquet.
        """
        metadata_files = sorted(self.output_dir.glob("text_metadata_*.parquet"))

        if not metadata_files:
            return

        manifest_data = []

        for metadata_file in metadata_files:
            try:
                shard_id = int(metadata_file.stem.split('_')[-1])
                embeddings_file = f"text_embeddings_{shard_id:04d}.npy"

                # Load metadata to get count
                metadata_df = pd.read_parquet(metadata_file)

                manifest_data.append({
                    'embeddings_file': embeddings_file,
                    'metadata_file': metadata_file.name,
                    'count': len(metadata_df)
                })

            except Exception as e:
                logger.warning(f"Failed to process {metadata_file} for manifest: {e}")

        if manifest_data:
            manifest_df = pd.DataFrame(manifest_data)
            manifest_path = self.output_dir / "text_shard_manifest.parquet"
            manifest_df.to_parquet(manifest_path, index=False)
            logger.info(f"Saved text shard manifest with {len(manifest_data)} shards")

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict]
    ):
        """
        Add text embeddings and metadata to shards.

        Args:
            embeddings: numpy array of shape (N, embedding_dim) with float32 embeddings
            metadata: List of dictionaries with metadata for each embedding
                     Must include: post_id, user_id
                     Optional: processed_text, original_text, timestamp_utc
        """
        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Mismatch: {len(embeddings)} embeddings but {len(metadata)} metadata records"
            )

        if self.embedding_dim is None:
            self.embedding_dim = embeddings.shape[1]
        elif embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {embeddings.shape[1]}"
            )

        # Add shard_id and embedding_idx to metadata
        for i, meta in enumerate(metadata):
            # Check if already exists
            post_id = meta['post_id']
            if post_id in self.index:
                logger.warning(f"Post ID {post_id} already exists, skipping")
                continue

            # Add to current shard
            self.current_embeddings.append(embeddings[i])

            # Enrich metadata with shard info
            enriched_meta = meta.copy()
            enriched_meta['shard_id'] = self.current_shard_id
            enriched_meta['embedding_idx'] = self.current_shard_count
            self.current_metadata.append(enriched_meta)

            self.current_shard_count += 1

            # Flush if shard is full
            if self.current_shard_count >= self.shard_size:
                self._flush_current_shard()

    def flush(self):
        """Flush any remaining data in current shard to disk."""
        if self.current_embeddings:
            self._flush_current_shard()

        # Always save manifest on flush
        self._save_manifest()

    def get_embedding(self, post_id: str) -> Optional[np.ndarray]:
        """
        Retrieve an embedding by post_id.

        Args:
            post_id: Post identifier

        Returns:
            Embedding array or None if not found
        """
        if post_id not in self.index:
            return None

        shard_id, embedding_idx = self.index[post_id]

        # Load the shard
        embeddings_path = self.output_dir / f"text_embeddings_{shard_id:04d}.npy"
        if not embeddings_path.exists():
            logger.error(f"Shard file not found: {embeddings_path}")
            return None

        embeddings = np.load(embeddings_path)
        return embeddings[embedding_idx]

    def get_all_embeddings(self) -> Iterator[Tuple[np.ndarray, Dict]]:
        """
        Iterate over all embeddings and their metadata.

        Yields:
            Tuple of (embedding, metadata_dict)
        """
        metadata_files = sorted(self.output_dir.glob("text_metadata_*.parquet"))

        for metadata_file in metadata_files:
            # Load metadata
            metadata_df = pd.read_parquet(metadata_file)

            # Load corresponding embeddings
            shard_id = int(metadata_file.stem.split('_')[-1])
            embeddings_path = self.output_dir / f"text_embeddings_{shard_id:04d}.npy"

            if not embeddings_path.exists():
                logger.warning(f"Embeddings file not found for {metadata_file}")
                continue

            embeddings = np.load(embeddings_path)

            # Yield each embedding with its metadata
            for idx, row in metadata_df.iterrows():
                yield embeddings[idx], row.to_dict()

    def get_existing_post_ids(self) -> set:
        """
        Get set of all existing post_ids.

        Returns:
            Set of post_id strings
        """
        return set(self.index.keys())

    def load_all_embeddings_as_array(self) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Load all embeddings and metadata into memory.

        Returns:
            Tuple of (embeddings array, metadata DataFrame)
        """
        embeddings_list = []
        metadata_list = []

        metadata_files = sorted(self.output_dir.glob("text_metadata_*.parquet"))

        for metadata_file in metadata_files:
            # Load metadata
            metadata_df = pd.read_parquet(metadata_file)
            metadata_list.append(metadata_df)

            # Load embeddings
            shard_id = int(metadata_file.stem.split('_')[-1])
            embeddings_path = self.output_dir / f"text_embeddings_{shard_id:04d}.npy"

            if embeddings_path.exists():
                embeddings = np.load(embeddings_path)
                embeddings_list.append(embeddings)

        if embeddings_list:
            all_embeddings = np.vstack(embeddings_list)
            all_metadata = pd.concat(metadata_list, ignore_index=True)
        else:
            all_embeddings = np.array([]).reshape(0, self.embedding_dim or 768)
            all_metadata = pd.DataFrame()

        return all_embeddings, all_metadata
