"""
Pair Extractor for DIRECT_PAIRWISE pipeline.

Aggregates image-level similarity pairs into user-level coordination pairs.
Unlike CO-IMAGE's graph-based approach, this outputs direct user pairs with evidence.
"""

import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class PairExtractor:
    """
    Extracts coordinated user pairs from image similarity pairs.

    For each pair of users with matching images:
    - Counts number of shared image pairs
    - Computes average, min, and max similarity
    - Collects evidence (the actual image pairs)
    """

    def __init__(self, min_match_count: int = 2):
        """
        Initialize pair extractor.

        Args:
            min_match_count: Minimum number of shared image pairs required
                             to consider users as coordinated (default: 2)
        """
        self.min_match_count = min_match_count
        self._evidence: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        self._similarities: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    def _pair_key(self, user_a: str, user_b: str) -> Tuple[str, str]:
        """Create canonical key for user pair (sorted order)."""
        return (user_a, user_b) if user_a < user_b else (user_b, user_a)

    def add_image_pair(
        self,
        user_a: str,
        user_b: str,
        image_id_1: int,
        image_id_2: int,
        similarity: float
    ) -> None:
        """
        Add an image pair between two users.

        Args:
            user_a: User ID of first image
            user_b: User ID of second image
            image_id_1: ID of first image
            image_id_2: ID of second image
            similarity: Cosine similarity of the image pair
        """
        # Skip self-matches
        if user_a == user_b:
            return

        key = self._pair_key(user_a, user_b)
        self._similarities[key].append(similarity)
        self._evidence[key].append({
            'image_id_1': int(image_id_1),
            'image_id_2': int(image_id_2),
            'similarity': float(similarity)
        })

    def process_image_pairs(self, pairs_df: pd.DataFrame) -> None:
        """
        Process multiple image pairs from a DataFrame.

        Args:
            pairs_df: DataFrame with columns:
                - user_id_1, user_id_2: User IDs
                - image_id_1, image_id_2: Image IDs
                - similarity: Cosine similarity
        """
        for _, row in pairs_df.iterrows():
            self.add_image_pair(
                user_a=str(row['user_id_1']),
                user_b=str(row['user_id_2']),
                image_id_1=row['image_id_1'],
                image_id_2=row['image_id_2'],
                similarity=float(row['similarity'])
            )

    def extract_user_pairs(self, pairs_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Extract coordinated user pairs.

        Args:
            pairs_df: Optional DataFrame to process first. If None,
                      uses already processed pairs.

        Returns:
            DataFrame with columns:
                - user_a, user_b: User IDs (canonical order)
                - match_count: Number of shared image pairs
                - avg_similarity: Average similarity
                - max_similarity: Maximum similarity
                - min_similarity: Minimum similarity
        """
        if pairs_df is not None:
            self.process_image_pairs(pairs_df)

        user_pairs = []

        for (user_a, user_b), similarities in self._similarities.items():
            match_count = len(similarities)

            # Apply minimum match count filter
            if match_count < self.min_match_count:
                continue

            user_pairs.append({
                'user_a': user_a,
                'user_b': user_b,
                'match_count': match_count,
                'avg_similarity': sum(similarities) / len(similarities),
                'max_similarity': max(similarities),
                'min_similarity': min(similarities)
            })

        if not user_pairs:
            return pd.DataFrame(columns=[
                'user_a', 'user_b', 'match_count',
                'avg_similarity', 'max_similarity', 'min_similarity'
            ])

        user_pairs_df = pd.DataFrame(user_pairs)
        # Sort by match_count descending, then avg_similarity descending
        user_pairs_df = user_pairs_df.sort_values(
            ['match_count', 'avg_similarity'],
            ascending=[False, False]
        )

        logger.info(
            f"Extracted {len(user_pairs_df)} user pairs "
            f"(min_match_count={self.min_match_count})"
        )

        return user_pairs_df.reset_index(drop=True)

    def get_evidence(self, user_a: str = None, user_b: str = None) -> dict:
        """
        Get evidence (image pairs) for user pairs.

        Args:
            user_a: Optional first user ID to filter
            user_b: Optional second user ID to filter

        Returns:
            Dict mapping "user_a|user_b" to list of image pair evidence
        """
        evidence = {}

        for (ua, ub), pairs in self._evidence.items():
            # Apply min_match_count filter
            if len(pairs) < self.min_match_count:
                continue

            # Filter by specific user pair if provided
            if user_a and user_b:
                key = self._pair_key(user_a, user_b)
                if (ua, ub) != key:
                    continue

            evidence[f"{ua}|{ub}"] = pairs

        return evidence

    def get_stats(self) -> dict:
        """Get statistics about the extracted pairs."""
        total_pairs = len(self._similarities)
        total_matches = sum(len(sims) for sims in self._similarities.values())
        strong_pairs = sum(
            1 for sims in self._similarities.values()
            if len(sims) >= self.min_match_count
        )

        all_similarities = [
            s for sims in self._similarities.values()
            for s in sims
        ]

        stats = {
            'total_user_pairs_before_filter': total_pairs,
            'total_image_matches': total_matches,
            'coordinated_pairs': strong_pairs,
            'min_match_count': self.min_match_count
        }

        if all_similarities:
            stats['overall_avg_similarity'] = sum(all_similarities) / len(all_similarities)
            stats['overall_max_similarity'] = max(all_similarities)
            stats['overall_min_similarity'] = min(all_similarities)

        return stats

    def __repr__(self) -> str:
        return f"PairExtractor(min_match_count={self.min_match_count})"
