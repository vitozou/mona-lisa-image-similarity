"""
Graph builder for converting similarity pairs into user-user edges.

Aggregates media-level matches into weighted user edges with evidence,
diversity, and timing features.
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

from .utils import (
    canonicalize_user_pair,
    compute_topm_mean,
    compute_timing_stats
)

logger = logging.getLogger(__name__)


class GraphBuilder:
    """
    Builds user-user coordination graph from media similarity pairs.
    
    Converts media-level matches into weighted edges with conservative
    rules to reduce false positives.
    """
    
    def __init__(
        self,
        min_match_count: int = 2,
        min_unique_posts: int = 2,
        min_topm_mean: float = 0.85,
        topm: int = 3,
        weight_method: str = "combined",
        drop_self_edges: bool = False
    ):
        """
        Initialize graph builder.
        
        Args:
            min_match_count: Minimum number of matches required (default: 2)
            min_unique_posts: Minimum unique posts per user (default: 2)
            min_topm_mean: Minimum topm_mean threshold (default: 0.85)
            topm: Number of top similarities to average (default: 3)
            weight_method: Edge weight method - "count", "similarity", or "combined" (default: "combined")
            drop_self_edges: Whether to drop edges where user_id_1 == user_id_2 (default: False)
        """
        self.min_match_count = min_match_count
        self.min_unique_posts = min_unique_posts
        self.min_topm_mean = min_topm_mean
        self.topm = topm
        self.weight_method = weight_method
        self.drop_self_edges = drop_self_edges
        
        if weight_method not in ["count", "similarity", "combined"]:
            raise ValueError(f"weight_method must be 'count', 'similarity', or 'combined', got '{weight_method}'")
    
    def clean_and_canonicalize(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and canonicalize similarity pairs.
        
        - Drops self-pairs (media_id_1 == media_id_2)
        - Optionally drops self-edges (user_id_1 == user_id_2)
        - Canonicalizes to (min, max) user pair
        - Ensures timestamps are UTC datetime
        - Computes dt_hours if not present
        
        Args:
            pairs_df: DataFrame with similarity pairs
            
        Returns:
            Cleaned and canonicalized DataFrame
        """
        df = pairs_df.copy()
        
        logger.info(f"Starting with {len(df)} pairs")
        
        # Drop self-pairs (same media)
        if 'media_id_1' in df.columns and 'media_id_2' in df.columns:
            self_pair_mask = df['media_id_1'] == df['media_id_2']
            df = df[~self_pair_mask]
            logger.info(f"Dropped {self_pair_mask.sum()} self-pairs (media_id_1 == media_id_2)")
        
        # Optionally drop self-edges (same user)
        if self.drop_self_edges and 'user_id_1' in df.columns and 'user_id_2' in df.columns:
            self_edge_mask = df['user_id_1'] == df['user_id_2']
            df = df[~self_edge_mask]
            logger.info(f"Dropped {self_edge_mask.sum()} self-edges (user_id_1 == user_id_2)")
        
        # Canonicalize user pairs to (min, max) format
        if 'user_id_1' in df.columns and 'user_id_2' in df.columns:
            # Create canonical pairs
            user_pairs = df.apply(
                lambda row: canonicalize_user_pair(row['user_id_1'], row['user_id_2']),
                axis=1
            )
            df['user_u'] = [pair[0] for pair in user_pairs]
            df['user_v'] = [pair[1] for pair in user_pairs]
            
            # Swap columns if needed (for consistency)
            swap_mask = df['user_id_1'] > df['user_id_2']
            
            # Swap user_id, post_id, timestamp, media_id columns if needed
            for col_suffix in ['user_id', 'post_id', 'timestamp', 'media_id']:
                col1 = f'{col_suffix}_1'
                col2 = f'{col_suffix}_2'
                if col1 in df.columns and col2 in df.columns:
                    df.loc[swap_mask, col1], df.loc[swap_mask, col2] = (
                        df.loc[swap_mask, col2],
                        df.loc[swap_mask, col1]
                    )
        
        # Ensure timestamps are datetime
        for col in ['timestamp_1', 'timestamp_2']:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        
        # Compute dt_hours if not present
        if 'time_diff_hours' not in df.columns and 'dt_hours' not in df.columns:
            if 'timestamp_1' in df.columns and 'timestamp_2' in df.columns:
                df['dt_hours'] = (df['timestamp_1'] - df['timestamp_2']).abs().dt.total_seconds() / 3600.0
        elif 'time_diff_hours' in df.columns:
            df['dt_hours'] = df['time_diff_hours']
        
        logger.info(f"After cleaning: {len(df)} pairs")
        return df
    
    def aggregate_user_edges(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate media matches into user-user edges.
        
        Groups by (user_u, user_v) and computes:
        - Evidence: match_count, mean_sim, max_sim, topm_mean
        - Diversity: unique_posts_u/v, unique_media_u/v
        - Timing: min_dt_hours, median_dt_hours, first_ts, last_ts, active_span_hours
        
        Args:
            pairs_df: Cleaned similarity pairs DataFrame
            
        Returns:
            DataFrame with aggregated user edges
        """
        if 'user_u' not in pairs_df.columns or 'user_v' not in pairs_df.columns:
            raise ValueError("pairs_df must have 'user_u' and 'user_v' columns (run clean_and_canonicalize first)")
        
        if len(pairs_df) == 0:
            return pd.DataFrame()
        
        # Group by user pair
        grouped = pairs_df.groupby(['user_u', 'user_v'])
        
        edges = []
        
        for (user_u, user_v), group in grouped:
            # Evidence strength
            match_count = len(group)
            similarities = group['similarity'].tolist()
            mean_sim = float(group['similarity'].mean())
            max_sim = float(group['similarity'].max())
            topm_mean = compute_topm_mean(similarities, self.topm)
            
            # Diversity
            unique_posts_u = group['post_id_1'].nunique() if 'post_id_1' in group.columns else 0
            unique_posts_v = group['post_id_2'].nunique() if 'post_id_2' in group.columns else 0
            unique_media_u = group['media_id_1'].nunique() if 'media_id_1' in group.columns else 0
            unique_media_v = group['media_id_2'].nunique() if 'media_id_2' in group.columns else 0
            
            # Timing statistics
            if 'timestamp_1' in group.columns and 'timestamp_2' in group.columns:
                timing_stats = compute_timing_stats(group['timestamp_1'], group['timestamp_2'])
            else:
                timing_stats = {
                    'min_dt_hours': 0.0,
                    'median_dt_hours': 0.0,
                    'first_ts': None,
                    'last_ts': None,
                    'active_span_hours': 0.0
                }
            
            edge = {
                'user_u': user_u,
                'user_v': user_v,
                'match_count': match_count,
                'mean_sim': mean_sim,
                'max_sim': max_sim,
                'topm_mean': topm_mean,
                'unique_posts_u': unique_posts_u,
                'unique_posts_v': unique_posts_v,
                'unique_media_u': unique_media_u,
                'unique_media_v': unique_media_v,
                **timing_stats
            }
            
            edges.append(edge)
        
        edges_df = pd.DataFrame(edges)
        logger.info(f"Aggregated into {len(edges_df)} user edges")
        
        return edges_df
    
    def apply_conservative_rules(self, edges_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply conservative rules to reduce false positives.
        
        Filters edges by:
        - match_count >= min_match_count
        - unique_posts_u >= min_unique_posts AND unique_posts_v >= min_unique_posts
        - topm_mean >= min_topm_mean
        
        Args:
            edges_df: DataFrame with aggregated user edges
            
        Returns:
            Filtered DataFrame
        """
        if len(edges_df) == 0:
            return edges_df
        
        df = edges_df.copy()
        initial_count = len(df)
        
        # Rule 1: Minimum match count
        df = df[df['match_count'] >= self.min_match_count]
        logger.info(f"After match_count >= {self.min_match_count}: {len(df)} edges (dropped {initial_count - len(df)})")
        
        # Rule 2: Minimum unique posts per user
        if self.min_unique_posts > 0:
            mask = (df['unique_posts_u'] >= self.min_unique_posts) & (df['unique_posts_v'] >= self.min_unique_posts)
            df = df[mask]
            logger.info(f"After unique_posts >= {self.min_unique_posts}: {len(df)} edges")
        
        # Rule 3: Minimum topm_mean threshold
        if self.min_topm_mean > 0:
            df = df[df['topm_mean'] >= self.min_topm_mean]
            logger.info(f"After topm_mean >= {self.min_topm_mean}: {len(df)} edges")
        
        logger.info(f"Conservative rules: {initial_count} -> {len(df)} edges")
        return df.reset_index(drop=True)
    
    def compute_edge_weights(self, edges_df: pd.DataFrame, method: Optional[str] = None) -> pd.DataFrame:
        """
        Compute edge weights.
        
        Methods:
        - "count": weight = match_count
        - "similarity": weight = topm_mean
        - "combined": weight = topm_mean * log(1 + match_count)
        
        Args:
            edges_df: DataFrame with user edges
            method: Weight method (uses self.weight_method if None)
            
        Returns:
            DataFrame with 'weight' column added
        """
        if method is None:
            method = self.weight_method
        
        df = edges_df.copy()
        
        if method == "count":
            df['weight'] = df['match_count']
        elif method == "similarity":
            df['weight'] = df['topm_mean']
        elif method == "combined":
            # topm_mean * log(1 + match_count)
            df['weight'] = df['topm_mean'] * np.log1p(df['match_count'])
        else:
            raise ValueError(f"Unknown weight method: {method}")
        
        logger.info(f"Computed edge weights using method: {method}")
        return df
    
    def build_graph(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Complete pipeline: clean → aggregate → filter → weight.
        
        Args:
            pairs_df: Raw similarity pairs DataFrame
            
        Returns:
            DataFrame with weighted user edges ready for clustering
        """
        # Step 0: Clean and canonicalize
        cleaned = self.clean_and_canonicalize(pairs_df)
        
        if len(cleaned) == 0:
            logger.warning("No pairs remaining after cleaning")
            return pd.DataFrame()
        
        # Step 1: Aggregate by user pairs
        edges = self.aggregate_user_edges(cleaned)
        
        if len(edges) == 0:
            logger.warning("No edges after aggregation")
            return pd.DataFrame()
        
        # Step 2: Apply conservative rules
        filtered = self.apply_conservative_rules(edges)
        
        if len(filtered) == 0:
            logger.warning("No edges remaining after conservative rules")
            return pd.DataFrame()
        
        # Step 3: Compute edge weights
        weighted = self.compute_edge_weights(filtered)
        
        logger.info(f"Graph construction complete: {len(weighted)} edges")
        return weighted

