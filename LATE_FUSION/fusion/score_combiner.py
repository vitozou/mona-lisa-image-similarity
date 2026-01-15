"""
Late Fusion Score Combiner

Combines image and text similarity scores using various fusion methods.
This is the core component that differentiates M2 Late Fusion from M1 Early Fusion.
"""

import numpy as np
import pandas as pd
from typing import Optional, Literal, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


FusionMethod = Literal['weighted_avg', 'max', 'geometric', 'harmonic']


class LateFusionCombiner:
    """
    Combines image and text similarity scores using late fusion.

    Late fusion keeps modalities separate until the final score combination,
    allowing independent thresholds and natural handling of missing modalities.
    """

    SUPPORTED_METHODS = ['weighted_avg', 'max', 'geometric', 'harmonic']

    def __init__(
        self,
        fusion_method: FusionMethod = 'weighted_avg',
        alpha: float = 0.5,
        image_threshold: float = 0.85,
        text_threshold: float = 0.80
    ):
        """
        Initialize the late fusion combiner.

        Args:
            fusion_method: Method for combining scores. One of:
                - 'weighted_avg': alpha * img + (1-alpha) * text
                - 'max': max(img, text) - catches coordination in EITHER modality
                - 'geometric': sqrt(img * text) - requires BOTH modalities
                - 'harmonic': 2*img*text/(img+text) - penalizes low scores
            alpha: Weight for image similarity (1-alpha for text).
                   Only used with 'weighted_avg'. Default 0.5 (equal weight).
            image_threshold: Minimum similarity for image pairs.
            text_threshold: Minimum similarity for text pairs.
        """
        if fusion_method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unknown fusion method: {fusion_method}. "
                f"Supported: {self.SUPPORTED_METHODS}"
            )

        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Alpha must be between 0 and 1, got {alpha}")

        self.fusion_method = fusion_method
        self.alpha = alpha
        self.image_threshold = image_threshold
        self.text_threshold = text_threshold

        logger.info(
            f"Initialized LateFusionCombiner: method={fusion_method}, "
            f"alpha={alpha}, img_thresh={image_threshold}, text_thresh={text_threshold}"
        )

    def combine_scores(
        self,
        img_sim: Optional[float],
        text_sim: Optional[float]
    ) -> Optional[float]:
        """
        Combine image and text similarity scores for a single pair.

        Args:
            img_sim: Image similarity score (None if missing)
            text_sim: Text similarity score (None if missing)

        Returns:
            Combined similarity score, or None if both inputs are None
        """
        # Handle missing modalities naturally
        if img_sim is None and text_sim is None:
            return None
        if img_sim is None:
            return text_sim
        if text_sim is None:
            return img_sim

        # Apply fusion method
        if self.fusion_method == 'weighted_avg':
            return self.alpha * img_sim + (1 - self.alpha) * text_sim

        elif self.fusion_method == 'max':
            return max(img_sim, text_sim)

        elif self.fusion_method == 'geometric':
            # Geometric mean requires both to be positive
            if img_sim <= 0 or text_sim <= 0:
                return max(img_sim, text_sim)
            return np.sqrt(img_sim * text_sim)

        elif self.fusion_method == 'harmonic':
            # Harmonic mean - penalizes low scores in either modality
            if img_sim <= 0 or text_sim <= 0:
                return max(img_sim, text_sim)
            return 2 * img_sim * text_sim / (img_sim + text_sim + 1e-8)

        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")

    def combine_pair_dataframes(
        self,
        image_pairs_df: Optional[pd.DataFrame],
        text_pairs_df: Optional[pd.DataFrame],
        join_on: str = 'post_id'
    ) -> pd.DataFrame:
        """
        Merge image and text pair DataFrames and combine scores.

        Args:
            image_pairs_df: DataFrame with image similarity pairs.
                Expected columns: post_id_1, post_id_2, user_id_1, user_id_2, similarity
            text_pairs_df: DataFrame with text similarity pairs.
                Expected columns: post_id_1, post_id_2, user_id_1, user_id_2, similarity
            join_on: Join key type - 'post_id' or 'user_id'

        Returns:
            DataFrame with columns:
                - post_id_1, post_id_2 (or user_id_1, user_id_2)
                - image_similarity, text_similarity
                - fused_similarity
                - fusion_type: 'both', 'image_only', 'text_only'
        """
        # Handle edge cases
        if image_pairs_df is None or len(image_pairs_df) == 0:
            if text_pairs_df is None or len(text_pairs_df) == 0:
                logger.warning("Both image and text pairs are empty")
                return pd.DataFrame()
            # Text only
            result = text_pairs_df.copy()
            result['image_similarity'] = None
            result['text_similarity'] = result['similarity']
            result['fused_similarity'] = result['similarity']
            result['fusion_type'] = 'text_only'
            return result

        if text_pairs_df is None or len(text_pairs_df) == 0:
            # Image only
            result = image_pairs_df.copy()
            result['image_similarity'] = result['similarity']
            result['text_similarity'] = None
            result['fused_similarity'] = result['similarity']
            result['fusion_type'] = 'image_only'
            return result

        # Prepare DataFrames for merge
        if join_on == 'post_id':
            join_cols = ['post_id_1', 'post_id_2']
        else:
            join_cols = ['user_id_1', 'user_id_2']

        # Canonicalize pair ordering (smaller ID first)
        image_pairs = self._canonicalize_pairs(image_pairs_df, join_cols)
        text_pairs = self._canonicalize_pairs(text_pairs_df, join_cols)

        # Rename similarity columns
        image_pairs = image_pairs.rename(columns={'similarity': 'image_similarity'})
        text_pairs = text_pairs.rename(columns={'similarity': 'text_similarity'})

        # Select columns for merge
        image_cols = join_cols + ['user_id_1', 'user_id_2', 'image_similarity']
        text_cols = join_cols + ['text_similarity']

        # Handle column existence
        image_merge_cols = [c for c in image_cols if c in image_pairs.columns]
        text_merge_cols = [c for c in text_cols if c in text_pairs.columns]

        image_pairs = image_pairs[image_merge_cols].drop_duplicates(subset=join_cols)
        text_pairs = text_pairs[text_merge_cols].drop_duplicates(subset=join_cols)

        # Outer join to keep pairs from both modalities
        merged = pd.merge(
            image_pairs,
            text_pairs,
            on=join_cols,
            how='outer'
        )

        # Determine fusion type
        merged['fusion_type'] = 'both'
        merged.loc[merged['image_similarity'].isna(), 'fusion_type'] = 'text_only'
        merged.loc[merged['text_similarity'].isna(), 'fusion_type'] = 'image_only'

        # Compute fused similarity
        merged['fused_similarity'] = merged.apply(
            lambda row: self.combine_scores(
                row['image_similarity'] if pd.notna(row['image_similarity']) else None,
                row['text_similarity'] if pd.notna(row['text_similarity']) else None
            ),
            axis=1
        )

        logger.info(
            f"Combined {len(image_pairs)} image pairs + {len(text_pairs)} text pairs "
            f"= {len(merged)} fused pairs"
        )

        # Log fusion type distribution
        fusion_counts = merged['fusion_type'].value_counts().to_dict()
        logger.info(f"Fusion type distribution: {fusion_counts}")

        return merged

    def combine_user_edges(
        self,
        image_edges_df: Optional[pd.DataFrame],
        text_edges_df: Optional[pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Combine user-level edge DataFrames from image and text tracks.

        Args:
            image_edges_df: DataFrame with user edges from image similarity.
                Expected columns: user_a, user_b, weight, match_count
            text_edges_df: DataFrame with user edges from text similarity.
                Expected columns: user_a, user_b, weight, match_count

        Returns:
            DataFrame with combined user edges including:
                - user_a, user_b
                - image_weight, text_weight
                - fused_weight
                - image_match_count, text_match_count
        """
        # Handle edge cases
        if image_edges_df is None or len(image_edges_df) == 0:
            if text_edges_df is None or len(text_edges_df) == 0:
                return pd.DataFrame()
            result = text_edges_df.copy()
            result['image_weight'] = None
            result['text_weight'] = result['weight']
            result['fused_weight'] = result['weight']
            return result

        if text_edges_df is None or len(text_edges_df) == 0:
            result = image_edges_df.copy()
            result['image_weight'] = result['weight']
            result['text_weight'] = None
            result['fused_weight'] = result['weight']
            return result

        # Canonicalize user pair ordering
        image_edges = self._canonicalize_user_pairs(image_edges_df)
        text_edges = self._canonicalize_user_pairs(text_edges_df)

        # Rename columns
        image_edges = image_edges.rename(columns={
            'weight': 'image_weight',
            'match_count': 'image_match_count'
        })
        text_edges = text_edges.rename(columns={
            'weight': 'text_weight',
            'match_count': 'text_match_count'
        })

        # Merge
        merged = pd.merge(
            image_edges[['user_a', 'user_b', 'image_weight', 'image_match_count']],
            text_edges[['user_a', 'user_b', 'text_weight', 'text_match_count']],
            on=['user_a', 'user_b'],
            how='outer'
        )

        # Fill NaN counts with 0
        merged['image_match_count'] = merged['image_match_count'].fillna(0).astype(int)
        merged['text_match_count'] = merged['text_match_count'].fillna(0).astype(int)

        # Compute fused weight
        merged['fused_weight'] = merged.apply(
            lambda row: self.combine_scores(
                row['image_weight'] if pd.notna(row['image_weight']) else None,
                row['text_weight'] if pd.notna(row['text_weight']) else None
            ),
            axis=1
        )

        logger.info(f"Combined user edges: {len(merged)} total edges")

        return merged

    def _canonicalize_pairs(
        self,
        df: pd.DataFrame,
        id_cols: list
    ) -> pd.DataFrame:
        """Ensure consistent ordering of ID pairs (smaller first)."""
        df = df.copy()
        col1, col2 = id_cols

        # Swap to ensure consistent ordering
        mask = df[col1] > df[col2]
        df.loc[mask, [col1, col2]] = df.loc[mask, [col2, col1]].values

        # Also swap user IDs if present
        if 'user_id_1' in df.columns and 'user_id_2' in df.columns:
            df.loc[mask, ['user_id_1', 'user_id_2']] = df.loc[mask, ['user_id_2', 'user_id_1']].values

        return df

    def _canonicalize_user_pairs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure consistent ordering of user pairs (smaller first)."""
        df = df.copy()

        if 'user_a' in df.columns and 'user_b' in df.columns:
            mask = df['user_a'] > df['user_b']
            df.loc[mask, ['user_a', 'user_b']] = df.loc[mask, ['user_b', 'user_a']].values

        return df

    def get_statistics(
        self,
        fused_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Get statistics about the fused pairs.

        Args:
            fused_df: DataFrame from combine_pair_dataframes()

        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_pairs': len(fused_df),
            'fusion_type_counts': fused_df['fusion_type'].value_counts().to_dict(),
            'fused_similarity': {
                'mean': fused_df['fused_similarity'].mean(),
                'std': fused_df['fused_similarity'].std(),
                'min': fused_df['fused_similarity'].min(),
                'max': fused_df['fused_similarity'].max()
            }
        }

        if 'image_similarity' in fused_df.columns:
            valid_img = fused_df['image_similarity'].dropna()
            if len(valid_img) > 0:
                stats['image_similarity'] = {
                    'count': len(valid_img),
                    'mean': valid_img.mean(),
                    'std': valid_img.std()
                }

        if 'text_similarity' in fused_df.columns:
            valid_txt = fused_df['text_similarity'].dropna()
            if len(valid_txt) > 0:
                stats['text_similarity'] = {
                    'count': len(valid_txt),
                    'mean': valid_txt.mean(),
                    'std': valid_txt.std()
                }

        return stats
