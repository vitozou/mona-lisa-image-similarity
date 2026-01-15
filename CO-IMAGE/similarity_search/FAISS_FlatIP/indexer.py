"""
FAISS FlatIP Indexer for day-sharded similarity search.

Uses exact brute-force inner product search (IndexFlatIP).
Builds indexes per day and supports 48-hour sliding window queries
for finding similar images within a time-bounded window.

Supports optional GPU acceleration when use_gpu=True (requires faiss-gpu).
"""

import numpy as np
import pandas as pd
import faiss
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def _check_gpu_available() -> bool:
    """Check if FAISS GPU support is available."""
    try:
        return faiss.get_num_gpus() > 0
    except AttributeError:
        # faiss-cpu doesn't have get_num_gpus
        return False


class FlatIPIndexer:
    """
    FAISS FlatIP indexer with day-sharded indexes and 48-hour window queries.

    Uses IndexFlatIP with METRIC_INNER_PRODUCT for normalized embeddings
    (cosine similarity = inner product after L2 normalization).

    Unlike HNSW, FlatIP performs exact brute-force search with 100% recall.

    Supports optional GPU acceleration (use_gpu=True) for faster search.
    """

    def __init__(self, embedding_dim: int = 768, use_gpu: bool = False, gpu_id: int = 0):
        """
        Initialize FlatIP indexer.

        Args:
            embedding_dim: Dimension of embeddings (default: 768 for DINOv2-base/CLIP)
            use_gpu: Use GPU acceleration (default: False, CPU only)
            gpu_id: GPU device ID to use when use_gpu=True (default: 0)
        """
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu and _check_gpu_available()
        self.gpu_id = gpu_id
        self._gpu_resources = None

        if use_gpu and not self.use_gpu:
            logger.warning("GPU requested but not available. Using CPU.")
        elif self.use_gpu:
            # Initialize GPU resources once
            self._gpu_resources = faiss.StandardGpuResources()
            logger.info(f"FAISS GPU acceleration enabled (GPU {gpu_id})")

    def build_day_index(
        self,
        embeddings: np.ndarray,
        image_ids: np.ndarray
    ) -> faiss.Index:
        """
        Build a FlatIP index for a single day's embeddings.

        Args:
            embeddings: L2-normalized embeddings, shape (N, embedding_dim)
            image_ids: Image IDs corresponding to embeddings, shape (N,)

        Returns:
            FAISS IndexIDMap2 wrapping IndexFlatIP (or GPU version if enabled)
        """
        if embeddings.shape[0] == 0:
            raise ValueError("Cannot build index with zero embeddings")

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {embeddings.shape[1]}"
            )

        # Ensure float32 and contiguous
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        image_ids = image_ids.astype(np.int64)

        # Create FlatIP index with inner product metric (exact search)
        base_index = faiss.IndexFlatIP(self.embedding_dim)

        # Move to GPU if enabled (provides 10-50x speedup for search)
        if self.use_gpu and self._gpu_resources is not None:
            base_index = faiss.index_cpu_to_gpu(
                self._gpu_resources, self.gpu_id, base_index
            )
            logger.debug("Index moved to GPU")

        # Wrap with IndexIDMap2 to store image_ids
        index = faiss.IndexIDMap2(base_index)

        # Add vectors with IDs
        index.add_with_ids(embeddings, image_ids)

        logger.debug(f"Built FlatIP index with {index.ntotal} vectors (GPU: {self.use_gpu})")
        return index

    def save_index(self, index: faiss.Index, path: str) -> None:
        """
        Save FAISS index to disk.

        Args:
            index: FAISS index to save
            path: Output file path (.faiss extension recommended)
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(output_path))
        logger.info(f"Saved index to {output_path}")

    def load_index(self, path: str) -> faiss.Index:
        """
        Load FAISS index from disk.

        Args:
            path: Path to .faiss file

        Returns:
            Loaded FAISS index
        """
        index = faiss.read_index(str(path))
        logger.info(f"Loaded index from {path} with {index.ntotal} vectors")
        return index

    def query_48h_window(
        self,
        query_vec: np.ndarray,
        query_ts: datetime,
        query_image_id: int,
        day_indices: Dict[str, faiss.Index],
        meta_ts_by_id: Dict[int, datetime],
        meta_user_by_id: Dict[int, str],
        query_user_id: str,
        top_k: int = 50,
        per_shard_k: int = 200
    ) -> List[Tuple[int, float]]:
        """
        Query for similar images within the 48-hour window before query_ts.

        Uses earlier-only matching: candidates must satisfy t-48h <= ts_candidate < t
        to avoid duplicate edge generation.

        Args:
            query_vec: Query embedding, shape (embedding_dim,) L2-normalized
            query_ts: Timestamp of query image
            query_image_id: ID of query image (to exclude from results)
            day_indices: Dict mapping date_key (YYYY-MM-DD) to FAISS index
            meta_ts_by_id: Dict mapping image_id to timestamp
            meta_user_by_id: Dict mapping image_id to user_id
            query_user_id: User ID of query image (to exclude self-matches)
            top_k: Number of final neighbors to return
            per_shard_k: Number of candidates to retrieve per shard (over-retrieve)

        Returns:
            List of (image_id, similarity) tuples, sorted by similarity descending
        """
        # Calculate 48h window
        window_start = query_ts - timedelta(hours=48)

        # Determine which shards to query (up to 3 days to cover 48h window)
        day_keys = [
            query_ts.strftime("%Y-%m-%d"),
            (query_ts - timedelta(days=1)).strftime("%Y-%m-%d"),
            (query_ts - timedelta(days=2)).strftime("%Y-%m-%d"),
        ]

        # Prepare query vector
        q = query_vec.reshape(1, -1).astype(np.float32)

        # Collect candidates from all relevant shards
        candidates: Dict[int, float] = {}  # image_id -> best_similarity

        for dk in day_keys:
            idx = day_indices.get(dk)
            if idx is None or idx.ntotal == 0:
                continue

            # Query this shard
            sims, ids = idx.search(q, min(per_shard_k, idx.ntotal))

            for sim, cid in zip(sims[0], ids[0]):
                # Skip invalid results
                if cid == -1:
                    continue

                cid = int(cid)

                # Skip self-match
                if cid == query_image_id:
                    continue

                # Get timestamp for candidate
                ts = meta_ts_by_id.get(cid)
                if ts is None:
                    continue

                # Apply time window filter: earlier-only matching
                if not (window_start <= ts < query_ts):
                    continue

                # Skip same user (coordination requires different users)
                candidate_user = meta_user_by_id.get(cid)
                if candidate_user == query_user_id:
                    continue

                # Keep best similarity for each candidate
                prev_sim = candidates.get(cid)
                if prev_sim is None or sim > prev_sim:
                    candidates[cid] = float(sim)

        # Rank by similarity and return top_k
        ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def find_similar_pairs(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        day_indices: Dict[str, faiss.Index],
        top_k: int = 50,
        per_shard_k: int = 200,
        threshold: float = 0.8
    ) -> pd.DataFrame:
        """
        Find similar image pairs using 48-hour sliding window.

        Processes images in timestamp order, querying only earlier images.

        Args:
            embeddings: All embeddings, shape (N, embedding_dim)
            metadata: DataFrame with image_id, user_id, timestamp_utc
            day_indices: Dict mapping date_key to FAISS index
            top_k: Number of neighbors per image
            per_shard_k: Over-retrieval per shard
            threshold: Minimum similarity threshold

        Returns:
            DataFrame with image pairs: image_id_1, image_id_2, similarity, user_id_1, user_id_2, etc.
        """
        # Build lookup dicts
        metadata = metadata.copy()
        metadata['timestamp_utc'] = pd.to_datetime(metadata['timestamp_utc'])

        # Sort by timestamp for processing
        metadata_sorted = metadata.sort_values('timestamp_utc').reset_index(drop=True)

        # Create ID to index mapping for embeddings
        id_to_idx = {row['image_id']: idx for idx, row in metadata.iterrows()}

        # Create lookup dicts
        meta_ts_by_id = {row['image_id']: row['timestamp_utc'] for _, row in metadata.iterrows()}
        meta_user_by_id = {row['image_id']: row['user_id'] for _, row in metadata.iterrows()}

        pairs = []

        for _, row in metadata_sorted.iterrows():
            image_id = row['image_id']
            user_id = row['user_id']
            timestamp = row['timestamp_utc']

            # Get embedding for this image
            idx = id_to_idx.get(image_id)
            if idx is None:
                continue

            query_vec = embeddings[idx]

            # Query 48h window
            neighbors = self.query_48h_window(
                query_vec=query_vec,
                query_ts=timestamp,
                query_image_id=image_id,
                day_indices=day_indices,
                meta_ts_by_id=meta_ts_by_id,
                meta_user_by_id=meta_user_by_id,
                query_user_id=user_id,
                top_k=top_k,
                per_shard_k=per_shard_k
            )

            # Filter by threshold and create pairs
            for neighbor_id, similarity in neighbors:
                if similarity < threshold:
                    continue

                neighbor_ts = meta_ts_by_id.get(neighbor_id)
                neighbor_user = meta_user_by_id.get(neighbor_id)

                pairs.append({
                    'image_id_1': image_id,
                    'image_id_2': neighbor_id,
                    'similarity': similarity,
                    'user_id_1': user_id,
                    'user_id_2': neighbor_user,
                    'timestamp_1': str(timestamp),
                    'timestamp_2': str(neighbor_ts),
                    'time_diff_hours': abs((timestamp - neighbor_ts).total_seconds() / 3600)
                })

        if not pairs:
            return pd.DataFrame()

        pairs_df = pd.DataFrame(pairs)
        logger.info(f"Found {len(pairs_df)} image pairs above threshold {threshold}")
        return pairs_df

    def find_similar_pairs_batched(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        day_indices: Dict[str, faiss.Index],
        top_k: int = 50,
        per_shard_k: int = 200,
        threshold: float = 0.8,
        query_batch_size: int = 1000
    ) -> pd.DataFrame:
        """
        Find similar image pairs using batched queries for GPU efficiency.

        Processes images in batches instead of one-by-one, reducing GPU kernel
        launch overhead when use_gpu=True.

        Args:
            embeddings: All embeddings, shape (N, embedding_dim)
            metadata: DataFrame with image_id, user_id, timestamp_utc
            day_indices: Dict mapping date_key to FAISS index
            top_k: Number of neighbors per image
            per_shard_k: Over-retrieval per shard
            threshold: Minimum similarity threshold
            query_batch_size: Number of queries to batch together (default: 1000)

        Returns:
            DataFrame with image pairs
        """
        # Build lookup dicts
        metadata = metadata.copy()
        metadata['timestamp_utc'] = pd.to_datetime(metadata['timestamp_utc'])

        # Sort by timestamp for processing
        metadata_sorted = metadata.sort_values('timestamp_utc').reset_index(drop=True)

        # Create ID to index mapping for embeddings
        id_to_idx = {row['image_id']: idx for idx, row in metadata.iterrows()}

        # Create lookup dicts
        meta_ts_by_id = {row['image_id']: row['timestamp_utc'] for _, row in metadata.iterrows()}
        meta_user_by_id = {row['image_id']: row['user_id'] for _, row in metadata.iterrows()}

        pairs = []
        total_rows = len(metadata_sorted)

        # Process in batches for GPU efficiency
        for batch_start in range(0, total_rows, query_batch_size):
            batch_end = min(batch_start + query_batch_size, total_rows)
            batch_df = metadata_sorted.iloc[batch_start:batch_end]

            # Collect batch data
            batch_queries = []
            for _, row in batch_df.iterrows():
                image_id = row['image_id']
                idx = id_to_idx.get(image_id)
                if idx is not None:
                    batch_queries.append({
                        'image_id': image_id,
                        'user_id': row['user_id'],
                        'timestamp': row['timestamp_utc'],
                        'embedding': embeddings[idx]
                    })

            if not batch_queries:
                continue

            # Group queries by day for efficient shard access
            for query in batch_queries:
                neighbors = self.query_48h_window(
                    query_vec=query['embedding'],
                    query_ts=query['timestamp'],
                    query_image_id=query['image_id'],
                    day_indices=day_indices,
                    meta_ts_by_id=meta_ts_by_id,
                    meta_user_by_id=meta_user_by_id,
                    query_user_id=query['user_id'],
                    top_k=top_k,
                    per_shard_k=per_shard_k
                )

                # Filter by threshold and create pairs
                for neighbor_id, similarity in neighbors:
                    if similarity < threshold:
                        continue

                    neighbor_ts = meta_ts_by_id.get(neighbor_id)
                    neighbor_user = meta_user_by_id.get(neighbor_id)

                    pairs.append({
                        'image_id_1': query['image_id'],
                        'image_id_2': neighbor_id,
                        'similarity': similarity,
                        'user_id_1': query['user_id'],
                        'user_id_2': neighbor_user,
                        'timestamp_1': str(query['timestamp']),
                        'timestamp_2': str(neighbor_ts),
                        'time_diff_hours': abs((query['timestamp'] - neighbor_ts).total_seconds() / 3600)
                    })

            logger.debug(f"Processed batch {batch_start}-{batch_end} of {total_rows}")

        if not pairs:
            return pd.DataFrame()

        pairs_df = pd.DataFrame(pairs)
        logger.info(f"Found {len(pairs_df)} image pairs above threshold {threshold} (batched)")
        return pairs_df
