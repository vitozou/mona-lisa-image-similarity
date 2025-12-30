"""
User Graph Builder for aggregating image matches into user-user edges.

Converts image-level similarity pairs into a user-level coordination graph.
"""

import pandas as pd
from collections import defaultdict
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class UserGraphBuilder:
    """
    Aggregates image-image matches into user-user edges.
    
    For each pair of users with matching images:
    - Accumulates sum of similarities
    - Counts number of matches
    - Computes average similarity as edge weight
    """
    
    def __init__(self, min_match_count: int = 2):
        """
        Initialize user graph builder.
        
        Args:
            min_match_count: Minimum number of image matches required to create
                             a user edge (default: 2 for higher precision)
        """
        self.min_match_count = min_match_count
        self.sum_sim = defaultdict(float)
        self.count = defaultdict(int)
    
    def _pair_key(self, user_a: str, user_b: str) -> Tuple[str, str]:
        """Create canonical key for user pair (sorted order)."""
        return (user_a, user_b) if user_a < user_b else (user_b, user_a)
    
    def add_image_match(
        self,
        user_a: str,
        user_b: str,
        similarity: float
    ) -> None:
        """
        Add an image match between two users.
        
        Args:
            user_a: User ID of first image
            user_b: User ID of second image
            similarity: Cosine similarity of the image pair
        """
        # Skip self-matches
        if user_a == user_b:
            return
        
        key = self._pair_key(user_a, user_b)
        self.sum_sim[key] += similarity
        self.count[key] += 1
    
    def add_image_pairs(self, pairs_df: pd.DataFrame) -> None:
        """
        Add multiple image matches from a DataFrame.
        
        Args:
            pairs_df: DataFrame with 'user_id_1', 'user_id_2', 'similarity' columns
        """
        for _, row in pairs_df.iterrows():
            self.add_image_match(
                user_a=str(row['user_id_1']),
                user_b=str(row['user_id_2']),
                similarity=float(row['similarity'])
            )
    
    def get_user_edges(self) -> pd.DataFrame:
        """
        Get the aggregated user-user edges.
        
        Applies min_match_count filter and computes average similarity.
        
        Returns:
            DataFrame with columns: user_a, user_b, weight, match_count
        """
        edges = []
        
        for (user_a, user_b), total_sim in self.sum_sim.items():
            match_count = self.count[(user_a, user_b)]
            
            # Apply minimum match count filter
            if match_count < self.min_match_count:
                continue
            
            weight = total_sim / match_count  # Average similarity
            
            edges.append({
                'user_a': user_a,
                'user_b': user_b,
                'weight': weight,
                'match_count': match_count
            })
        
        if not edges:
            return pd.DataFrame(columns=['user_a', 'user_b', 'weight', 'match_count'])
        
        edges_df = pd.DataFrame(edges)
        edges_df = edges_df.sort_values('weight', ascending=False)
        
        logger.info(
            f"Built user graph: {len(edges_df)} edges "
            f"(min_match_count={self.min_match_count})"
        )
        
        return edges_df.reset_index(drop=True)
    
    def save_edges(self, output_path: str, format: str = 'csv') -> None:
        """
        Save user edges to file.
        
        Args:
            output_path: Output file path
            format: Output format ('csv' or 'parquet')
        """
        edges_df = self.get_user_edges()
        
        if format == 'parquet':
            edges_df.to_parquet(output_path, index=False)
        else:
            edges_df.to_csv(output_path, index=False)
        
        logger.info(f"Saved {len(edges_df)} user edges to {output_path}")
    
    def get_stats(self) -> dict:
        """Get statistics about the accumulated matches."""
        total_pairs = len(self.sum_sim)
        total_matches = sum(self.count.values())
        strong_pairs = sum(1 for c in self.count.values() if c >= self.min_match_count)
        
        return {
            'total_user_pairs': total_pairs,
            'total_image_matches': total_matches,
            'strong_pairs': strong_pairs,
            'min_match_count': self.min_match_count
        }
