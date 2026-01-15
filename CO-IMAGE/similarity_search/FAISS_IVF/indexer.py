"""
FAISS IVF Indexer for day-sharded similarity search.

Uses IVF (Inverted File Index) with k-means clustering for approximate search.
Builds indexes per day and supports 48-hour sliding window queries
for finding similar images within a time-bounded window.
"""

import numpy as np
import pandas as pd
import faiss
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class IVFIndexer:
    """
    FAISS IVF indexer with day-sharded indexes and 48-hour window queries.

    Uses IndexIVFFlat with METRIC_INNER_PRODUCT for normalized embeddings
    (cosine similarity = inner product after L2 normalization).

    IVF partitions the vector space into clusters using k-means, then
    searches only the most relevant clusters for faster approximate search.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        nlist: int = 128,
        nprobe: int = 6
    ):
        """
        Initialize IVF indexer.

        Args:
            embedding_dim: Dimension of embeddings (default: 768 for DINOv2-base/CLIP)
            nlist: Number of Voronoi cells/clusters (default: 128)
            nprobe: Number of clusters to search per query (default: 6)
        """
        self.embedding_dim = embedding_dim
        self.nlist = nlist
        self.nprobe = nprobe
        self.is_trained = False
        self._trained_centroids = None

    def auto_configure(self, n_vectors: int, target_recall: float = 0.95) -> None:
        """
        Auto-configure nlist and nprobe based on dataset size and target recall.

        Call this before train() to set optimal parameters for your dataset.
        Uses heuristics based on FAISS best practices:
        - nlist = 4 * sqrt(N), clamped to [128, 4096]
        - nprobe based on target recall level

        Args:
            n_vectors: Expected number of vectors in the dataset
            target_recall: Target recall rate (0.95 for ~95% recall, 0.99 for ~99%)

        Example:
            indexer = IVFIndexer()
            indexer.auto_configure(n_vectors=500000, target_recall=0.95)
            indexer.train(training_embeddings)
        """
        import math

        # Calculate nlist: rule of thumb is 4 * sqrt(N)
        # Clamp between 128 (minimum for reasonable clustering) and 4096 (memory bound)
        nlist = int(4 * math.sqrt(n_vectors))
        nlist = max(128, min(nlist, 4096))

        # Calculate nprobe based on target recall
        # Higher nprobe = higher recall but slower search
        if target_recall >= 0.99:
            # ~99% recall: search 25% of clusters
            nprobe = max(8, nlist // 4)
        elif target_recall >= 0.97:
            # ~97% recall: search 12.5% of clusters
            nprobe = max(6, nlist // 8)
        elif target_recall >= 0.95:
            # ~95% recall: search 6.25% of clusters
            nprobe = max(4, nlist // 16)
        else:
            # Lower recall acceptable: search fewer clusters for speed
            nprobe = max(2, nlist // 32)

        old_nlist, old_nprobe = self.nlist, self.nprobe
        self.nlist = nlist
        self.nprobe = nprobe

        logger.info(
            f"Auto-configured IVF for {n_vectors:,} vectors, {target_recall:.0%} target recall: "
            f"nlist={nlist} (was {old_nlist}), nprobe={nprobe} (was {old_nprobe})"
        )

    def train(self, embeddings: np.ndarray) -> None:
        """
        Train the IVF index using k-means clustering.

        Must be called before build_day_index(). Training learns cluster
        centroids that will be reused for all day-sharded indexes.

        Args:
            embeddings: Training embeddings, shape (N, embedding_dim).
                        Should be representative of the full dataset.
        """
        if embeddings.shape[0] < self.nlist:
            # Reduce nlist if not enough training data
            adjusted_nlist = max(1, embeddings.shape[0] // 4)
            logger.warning(
                f"Not enough training data ({embeddings.shape[0]} vectors) "
                f"for nlist={self.nlist}. Reducing to nlist={adjusted_nlist}"
            )
            self.nlist = adjusted_nlist

        # Ensure float32 and contiguous
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))

        # Create quantizer (used for cluster assignment)
        quantizer = faiss.IndexFlatIP(self.embedding_dim)

        # Create IVF index
        index = faiss.IndexIVFFlat(
            quantizer,
            self.embedding_dim,
            self.nlist,
            faiss.METRIC_INNER_PRODUCT
        )

        # Train k-means clustering
        logger.info(f"Training IVF index with nlist={self.nlist} on {len(embeddings)} vectors...")
        index.train(embeddings)

        # Store trained centroids for reuse
        self._trained_centroids = faiss.vector_to_array(
            index.quantizer.xb
        ).reshape(self.nlist, self.embedding_dim).copy()

        self.is_trained = True
        logger.info(f"IVF training complete. Learned {self.nlist} cluster centroids.")

    def build_day_index(
        self,
        embeddings: np.ndarray,
        image_ids: np.ndarray
    ) -> faiss.Index:
        """
        Build an IVF index for a single day's embeddings.

        Args:
            embeddings: L2-normalized embeddings, shape (N, embedding_dim)
            image_ids: Image IDs corresponding to embeddings, shape (N,)

        Returns:
            FAISS IndexIDMap2 wrapping IndexIVFFlat
        """
        if not self.is_trained:
            raise RuntimeError(
                "IVF index must be trained before building day indexes. "
                "Call train() first."
            )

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

        # Create quantizer with trained centroids
        quantizer = faiss.IndexFlatIP(self.embedding_dim)
        quantizer.add(self._trained_centroids)

        # Create IVF index with pre-trained quantizer
        base_index = faiss.IndexIVFFlat(
            quantizer,
            self.embedding_dim,
            self.nlist,
            faiss.METRIC_INNER_PRODUCT
        )

        # Mark as trained (we've already set the centroids)
        base_index.is_trained = True
        base_index.nprobe = self.nprobe

        # Wrap with IndexIDMap2 to store image_ids
        index = faiss.IndexIDMap2(base_index)

        # Add vectors with IDs
        index.add_with_ids(embeddings, image_ids)

        logger.debug(f"Built IVF index with {index.ntotal} vectors (nlist={self.nlist}, nprobe={self.nprobe})")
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

        # Set nprobe on loaded index
        if hasattr(index, 'index') and hasattr(index.index, 'nprobe'):
            index.index.nprobe = self.nprobe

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
