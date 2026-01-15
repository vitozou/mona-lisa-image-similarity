"""
Simple Graph Builder for M4 Dual Clustering Pipeline

Builds user-user graphs from similarity pairs.
"""

import pandas as pd
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SimpleGraphBuilder:
    """
    Build user-user similarity graph from post pairs.

    Aggregates post-level similarity into user-level edges.
    """

    def __init__(
        self,
        min_matches: int = 2,
        weight_method: str = 'combined'
    ):
        """
        Initialize graph builder.

        Args:
            min_matches: Minimum matches to form an edge
            weight_method: Method for computing edge weights
        """
        self.min_matches = min_matches
        self.weight_method = weight_method
        logger.info(
            f"Initialized GraphBuilder: min_matches={min_matches}, "
            f"weight_method={weight_method}"
        )

    def build_from_pairs(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build user graph from similarity pairs.

        Args:
            pairs_df: DataFrame with columns:
                post_id_1, post_id_2, user_id_1, user_id_2, similarity

        Returns:
            DataFrame with columns: user_id_1, user_id_2, weight, match_count
        """
        if len(pairs_df) == 0:
            return pd.DataFrame()

        # Aggregate by user pair
        user_pairs = pairs_df.groupby(['user_id_1', 'user_id_2']).agg({
            'similarity': ['mean', 'max', 'count']
        }).reset_index()

        user_pairs.columns = ['user_id_1', 'user_id_2', 'avg_sim', 'max_sim', 'match_count']

        # Filter by minimum matches
        user_pairs = user_pairs[user_pairs['match_count'] >= self.min_matches]

        # Compute weight
        if self.weight_method == 'combined':
            user_pairs['weight'] = (
                user_pairs['avg_sim'] * 0.5 +
                user_pairs['max_sim'] * 0.3 +
                (user_pairs['match_count'] / user_pairs['match_count'].max()) * 0.2
            )
        elif self.weight_method == 'average':
            user_pairs['weight'] = user_pairs['avg_sim']
        elif self.weight_method == 'max':
            user_pairs['weight'] = user_pairs['max_sim']
        elif self.weight_method == 'count':
            user_pairs['weight'] = user_pairs['match_count'] / user_pairs['match_count'].max()
        else:
            user_pairs['weight'] = user_pairs['avg_sim']

        logger.info(f"Built graph with {len(user_pairs)} edges")

        return user_pairs[['user_id_1', 'user_id_2', 'weight', 'match_count']]
