"""
Simple FAISS Index for M4 Dual Clustering Pipeline

Provides basic FAISS functionality for similarity search.
"""

import numpy as np
import pandas as pd
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class SimpleFAISSIndex:
    """
    Simple FAISS index for similarity search.

    Uses FlatIP (inner product) index for exact cosine similarity
    on normalized vectors.
    """

    def __init__(
        self,
        embedding_dim: int,
        index_type: str = 'FlatIP'
    ):
        """
        Initialize FAISS index.

        Args:
            embedding_dim: Dimension of embeddings
            index_type: Type of index (only FlatIP supported)
        """
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss not installed. Install with: pip install faiss-cpu"
            )

        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatIP(embedding_dim)

        self.post_ids: List[str] = []
        self.user_ids: List[str] = []

        logger.info(f"Initialized FAISS index: dim={embedding_dim}")

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        post_ids: List[str],
        user_ids: List[str]
    ) -> None:
        """Add embeddings to the index."""
        embeddings = embeddings.astype(np.float32)
        self.index.add(embeddings)
        self.post_ids.extend(post_ids)
        self.user_ids.extend(user_ids)
        logger.info(f"Added {len(embeddings)} embeddings to index")

    def find_all_pairs(
        self,
        threshold: float = 0.85,
        k: int = 50,
        show_progress: bool = False
    ) -> pd.DataFrame:
        """Find all similar pairs above threshold."""
        if self.index.ntotal == 0:
            return pd.DataFrame()

        all_embeddings = self.index.reconstruct_n(0, self.index.ntotal)

        pairs = []
        seen = set()

        iterator = range(self.index.ntotal)
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Finding similar pairs")

        for i in iterator:
            distances, indices = self.index.search(
                all_embeddings[i:i+1], min(k, self.index.ntotal)
            )

            for dist, j in zip(distances[0], indices[0]):
                if j <= i or j < 0:
                    continue
                if dist < threshold:
                    continue
                if self.user_ids[i] == self.user_ids[j]:
                    continue

                pair_key = (min(i, j), max(i, j))
                if pair_key in seen:
                    continue
                seen.add(pair_key)

                pairs.append({
                    'post_id_1': self.post_ids[i],
                    'post_id_2': self.post_ids[j],
                    'user_id_1': self.user_ids[i],
                    'user_id_2': self.user_ids[j],
                    'similarity': float(dist)
                })

        logger.info(f"Found {len(pairs)} similar pairs")
        return pd.DataFrame(pairs)
