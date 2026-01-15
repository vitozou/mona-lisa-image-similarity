"""
Unified Cross-Modal Index

Single FAISS index containing both image and text embeddings with type tracking.
Supports filtering by match type to enable M3's unique cross-modal detection.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Literal, Dict, Tuple, Any
from pathlib import Path
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

MatchType = Literal['image', 'text', 'cross', 'all']


class UnifiedCrossModalIndex:
    """
    Unified FAISS index for cross-modal similarity search.

    Contains both image and text embeddings in the same index, with metadata
    tracking which type each embedding is. Supports filtering by match type:
    - 'image': image↔image matches only (same as baseline)
    - 'text': text↔text matches only
    - 'cross': image↔text matches only (M3's unique capability!)
    - 'all': all match types
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        cross_modal_threshold: float = 0.25,
        within_modal_threshold: float = 0.80
    ):
        """
        Initialize the unified cross-modal index.

        Args:
            embedding_dim: Dimension of embeddings (768 for CLIP ViT-L/14)
            cross_modal_threshold: Similarity threshold for cross-modal matches (lower)
            within_modal_threshold: Similarity threshold for within-modal matches (higher)
        """
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss not installed. "
                "Install with: pip install faiss-cpu (or faiss-gpu)"
            )

        self.embedding_dim = embedding_dim
        self.cross_modal_threshold = cross_modal_threshold
        self.within_modal_threshold = within_modal_threshold

        # Create FAISS index (Inner Product for cosine similarity on normalized vectors)
        self.index = faiss.IndexFlatIP(embedding_dim)

        # Metadata tracking
        self.embedding_types: List[str] = []  # 'image' or 'text'
        self.post_ids: List[str] = []
        self.user_ids: List[str] = []
        self.timestamps: List[Optional[datetime]] = []

        # Mapping from post_id to index position
        self.post_id_to_idx: Dict[str, int] = {}

        logger.info(
            f"Initialized UnifiedCrossModalIndex: dim={embedding_dim}, "
            f"cross_thresh={cross_modal_threshold}, within_thresh={within_modal_threshold}"
        )

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        post_ids: List[str],
        user_ids: List[str],
        modality_type: Literal['image', 'text'],
        timestamps: Optional[List[datetime]] = None
    ) -> None:
        """
        Add embeddings to the unified index with type tracking.

        Args:
            embeddings: Embedding vectors (N, embedding_dim)
            post_ids: Post IDs corresponding to each embedding
            user_ids: User IDs corresponding to each embedding
            modality_type: 'image' or 'text'
            timestamps: Optional timestamps for time filtering
        """
        if len(embeddings) == 0:
            return

        # Ensure float32 for FAISS
        embeddings = embeddings.astype(np.float32)

        # Get current index size (starting position for new embeddings)
        start_idx = self.index.ntotal

        # Add to FAISS index
        self.index.add(embeddings)

        # Update metadata
        self.embedding_types.extend([modality_type] * len(embeddings))
        self.post_ids.extend(post_ids)
        self.user_ids.extend(user_ids)

        if timestamps:
            self.timestamps.extend(timestamps)
        else:
            self.timestamps.extend([None] * len(embeddings))

        # Update post_id to index mapping
        for i, post_id in enumerate(post_ids):
            self.post_id_to_idx[post_id] = start_idx + i

        logger.info(
            f"Added {len(embeddings)} {modality_type} embeddings. "
            f"Total index size: {self.index.ntotal}"
        )

    def _get_match_type(
        self,
        type_a: str,
        type_b: str
    ) -> str:
        """Determine the match type between two embeddings."""
        if type_a == type_b:
            return f"{type_a}-{type_b}"  # 'image-image' or 'text-text'
        else:
            return "cross"  # image-text or text-image

    def _get_threshold(
        self,
        match_type: str
    ) -> float:
        """Get the appropriate threshold for a match type."""
        if match_type == "cross":
            return self.cross_modal_threshold
        else:
            return self.within_modal_threshold

    def search(
        self,
        query_embedding: np.ndarray,
        query_idx: int,
        k: int = 50,
        match_types: List[MatchType] = ['all'],
        time_window_hours: Optional[int] = None
    ) -> List[Tuple[int, float, str]]:
        """
        Search for similar embeddings with type filtering.

        Args:
            query_embedding: Query embedding vector
            query_idx: Index of the query in this index (to exclude self-match)
            k: Number of neighbors to retrieve
            match_types: Which match types to include
            time_window_hours: Optional time window filter

        Returns:
            List of (index, similarity, match_type) tuples
        """
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)

        # Search more candidates to allow for filtering
        search_k = min(k * 3, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, search_k)

        query_type = self.embedding_types[query_idx]
        query_user = self.user_ids[query_idx]
        query_time = self.timestamps[query_idx]

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == query_idx:
                continue  # Skip self-match

            if idx < 0 or idx >= len(self.embedding_types):
                continue

            result_type = self.embedding_types[idx]
            result_user = self.user_ids[idx]
            result_time = self.timestamps[idx]

            # Skip same user
            if query_user == result_user:
                continue

            # Determine match type
            match_type = self._get_match_type(query_type, result_type)

            # Filter by requested match types
            if 'all' not in match_types:
                if match_type == 'cross' and 'cross' not in match_types:
                    continue
                if match_type == 'image-image' and 'image' not in match_types:
                    continue
                if match_type == 'text-text' and 'text' not in match_types:
                    continue

            # Apply appropriate threshold
            threshold = self._get_threshold(match_type)
            if dist < threshold:
                continue

            # Time window filter
            if time_window_hours and query_time and result_time:
                time_diff = abs((query_time - result_time).total_seconds() / 3600)
                if time_diff > time_window_hours:
                    continue

            results.append((idx, float(dist), match_type))

            if len(results) >= k:
                break

        return results

    def find_all_pairs(
        self,
        match_types: List[MatchType] = ['all'],
        k: int = 50,
        time_window_hours: Optional[int] = None,
        show_progress: bool = False
    ) -> pd.DataFrame:
        """
        Find all similar pairs with match type filtering.

        Args:
            match_types: Which match types to include ('image', 'text', 'cross', 'all')
            k: Number of neighbors per query
            time_window_hours: Optional time window filter
            show_progress: Whether to show progress bar

        Returns:
            DataFrame with columns:
                - post_id_1, post_id_2
                - user_id_1, user_id_2
                - similarity
                - match_type ('image-image', 'text-text', or 'cross')
                - type_1, type_2 ('image' or 'text')
        """
        if self.index.ntotal == 0:
            return pd.DataFrame()

        # Get all embeddings
        all_embeddings = self.index.reconstruct_n(0, self.index.ntotal)

        pairs = []
        seen_pairs = set()

        iterator = range(self.index.ntotal)
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Finding similar pairs")

        for i in iterator:
            results = self.search(
                all_embeddings[i],
                query_idx=i,
                k=k,
                match_types=match_types,
                time_window_hours=time_window_hours
            )

            for idx, similarity, match_type in results:
                # Canonicalize pair (smaller post_id first)
                post_a, post_b = self.post_ids[i], self.post_ids[idx]
                if post_a > post_b:
                    post_a, post_b = post_b, post_a
                    i_canonical, idx_canonical = idx, i
                else:
                    i_canonical, idx_canonical = i, idx

                pair_key = (post_a, post_b)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                pairs.append({
                    'post_id_1': post_a,
                    'post_id_2': post_b,
                    'user_id_1': self.user_ids[i_canonical],
                    'user_id_2': self.user_ids[idx_canonical],
                    'similarity': similarity,
                    'match_type': match_type,
                    'type_1': self.embedding_types[i_canonical],
                    'type_2': self.embedding_types[idx_canonical]
                })

        df = pd.DataFrame(pairs)

        if len(df) > 0:
            # Log match type distribution
            match_counts = df['match_type'].value_counts().to_dict()
            logger.info(f"Found {len(df)} pairs. Match types: {match_counts}")

        return df

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the index."""
        type_counts = {}
        for t in self.embedding_types:
            type_counts[t] = type_counts.get(t, 0) + 1

        return {
            'total_embeddings': self.index.ntotal,
            'embedding_dim': self.embedding_dim,
            'type_distribution': type_counts,
            'cross_modal_threshold': self.cross_modal_threshold,
            'within_modal_threshold': self.within_modal_threshold,
            'unique_posts': len(set(self.post_ids)),
            'unique_users': len(set(self.user_ids))
        }

    def save(self, output_dir: Path) -> None:
        """Save the index and metadata to disk."""
        import faiss
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(output_dir / 'unified_index.faiss'))

        # Save metadata
        metadata = pd.DataFrame({
            'post_id': self.post_ids,
            'user_id': self.user_ids,
            'embedding_type': self.embedding_types,
            'timestamp': self.timestamps
        })
        metadata.to_parquet(output_dir / 'unified_metadata.parquet', index=False)

        # Save config
        config = {
            'embedding_dim': self.embedding_dim,
            'cross_modal_threshold': self.cross_modal_threshold,
            'within_modal_threshold': self.within_modal_threshold
        }
        pd.DataFrame([config]).to_parquet(output_dir / 'index_config.parquet', index=False)

        logger.info(f"Saved unified index to {output_dir}")

    @classmethod
    def load(cls, input_dir: Path) -> 'UnifiedCrossModalIndex':
        """Load the index and metadata from disk."""
        import faiss
        input_dir = Path(input_dir)

        # Load config
        config = pd.read_parquet(input_dir / 'index_config.parquet').iloc[0].to_dict()

        # Create instance
        instance = cls(
            embedding_dim=int(config['embedding_dim']),
            cross_modal_threshold=float(config['cross_modal_threshold']),
            within_modal_threshold=float(config['within_modal_threshold'])
        )

        # Load FAISS index
        instance.index = faiss.read_index(str(input_dir / 'unified_index.faiss'))

        # Load metadata
        metadata = pd.read_parquet(input_dir / 'unified_metadata.parquet')
        instance.post_ids = metadata['post_id'].tolist()
        instance.user_ids = metadata['user_id'].tolist()
        instance.embedding_types = metadata['embedding_type'].tolist()
        instance.timestamps = metadata['timestamp'].tolist()

        # Rebuild post_id mapping
        instance.post_id_to_idx = {
            post_id: idx for idx, post_id in enumerate(instance.post_ids)
        }

        logger.info(f"Loaded unified index from {input_dir}")
        return instance
