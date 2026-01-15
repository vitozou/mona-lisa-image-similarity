"""
Intersection Rules for M4 Dual Clustering Pipeline

Applies different intersection logic to combine cluster results from
image and text pipelines. This is M4's core innovation: cluster-level
fusion rather than embedding or score fusion.

Supported rules:
- strict_and: User must be in BOTH image AND text clusters (highest precision)
- relaxed_or: User in EITHER image OR text cluster (higher recall)
- weighted: Weighted combination of cluster membership scores
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Literal
import logging

logger = logging.getLogger(__name__)

IntersectionRule = Literal['strict_and', 'relaxed_or', 'weighted']


class IntersectionRules:
    """
    Apply intersection logic to combine cluster results from dual pipelines.

    This is the key differentiator for M4: instead of fusing at the embedding
    level (M1) or score level (M2), we fuse at the cluster level. This provides
    the highest precision because users must be flagged by BOTH modalities.
    """

    SUPPORTED_RULES = ['strict_and', 'relaxed_or', 'weighted']

    def __init__(
        self,
        rule: IntersectionRule = 'strict_and',
        weight_image: float = 0.5,
        min_cluster_size: int = 3
    ):
        """
        Initialize intersection rules.

        Args:
            rule: Intersection rule to apply ('strict_and', 'relaxed_or', 'weighted')
            weight_image: Weight for image cluster score (only for 'weighted' rule)
            min_cluster_size: Minimum cluster size to include in output
        """
        if rule not in self.SUPPORTED_RULES:
            raise ValueError(
                f"Unknown rule: {rule}. Supported: {self.SUPPORTED_RULES}"
            )

        self.rule = rule
        self.weight_image = weight_image
        self.weight_text = 1 - weight_image
        self.min_cluster_size = min_cluster_size

        logger.info(
            f"Initialized IntersectionRules: rule={rule}, "
            f"weight_image={weight_image}, min_cluster_size={min_cluster_size}"
        )

    def _prepare_clusters(
        self,
        clusters_df: pd.DataFrame,
        modality: str
    ) -> pd.DataFrame:
        """
        Prepare cluster DataFrame with standardized columns.

        Args:
            clusters_df: Raw cluster assignments
            modality: 'image' or 'text'

        Returns:
            DataFrame with columns: user_id, cluster_id_{modality}, score_{modality}
        """
        df = clusters_df.copy()

        # Ensure user_id is string
        df['user_id'] = df['user_id'].astype(str)

        # Rename columns to include modality
        df = df.rename(columns={
            'cluster_id': f'cluster_id_{modality}'
        })

        # Add score column if not present
        score_col = f'score_{modality}'
        if 'cluster_score' in df.columns:
            df[score_col] = df['cluster_score']
        elif 'score' in df.columns:
            df[score_col] = df['score']
        else:
            # Default score of 1.0 if not provided
            df[score_col] = 1.0

        # Keep only needed columns
        cols = ['user_id', f'cluster_id_{modality}', score_col]
        return df[[c for c in cols if c in df.columns]]

    def strict_and(
        self,
        image_clusters: pd.DataFrame,
        text_clusters: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Strict AND: Only users in BOTH image AND text clusters.

        This is the highest precision approach. Users are only flagged as
        coordinated if they appear in clusters from BOTH modalities.

        Args:
            image_clusters: Image pipeline cluster assignments
            text_clusters: Text pipeline cluster assignments

        Returns:
            DataFrame with users in both clusters
        """
        img_df = self._prepare_clusters(image_clusters, 'image')
        txt_df = self._prepare_clusters(text_clusters, 'text')

        # Inner join: only users in BOTH
        merged = img_df.merge(txt_df, on='user_id', how='inner')

        # Compute combined score (average)
        merged['final_score'] = (
            merged['score_image'] + merged['score_text']
        ) / 2

        # Add evidence column
        merged['evidence'] = 'both_modalities'

        logger.info(
            f"Strict AND: {len(img_df)} image users + {len(txt_df)} text users "
            f"→ {len(merged)} users in both"
        )

        return merged

    def relaxed_or(
        self,
        image_clusters: pd.DataFrame,
        text_clusters: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Relaxed OR: Users in EITHER image OR text cluster.

        This is a higher recall approach. Users are flagged if they appear
        in clusters from either modality.

        Args:
            image_clusters: Image pipeline cluster assignments
            text_clusters: Text pipeline cluster assignments

        Returns:
            DataFrame with users in either cluster
        """
        img_df = self._prepare_clusters(image_clusters, 'image')
        txt_df = self._prepare_clusters(text_clusters, 'text')

        # Outer join: users in EITHER
        merged = img_df.merge(txt_df, on='user_id', how='outer')

        # Fill NaN scores with 0
        merged['score_image'] = merged['score_image'].fillna(0)
        merged['score_text'] = merged['score_text'].fillna(0)

        # Compute final score (max of available scores)
        merged['final_score'] = merged[['score_image', 'score_text']].max(axis=1)

        # Add evidence column
        def get_evidence(row):
            has_image = pd.notna(row.get('cluster_id_image'))
            has_text = pd.notna(row.get('cluster_id_text'))
            if has_image and has_text:
                return 'both_modalities'
            elif has_image:
                return 'image_only'
            else:
                return 'text_only'

        merged['evidence'] = merged.apply(get_evidence, axis=1)

        logger.info(
            f"Relaxed OR: {len(img_df)} image users + {len(txt_df)} text users "
            f"→ {len(merged)} total unique users"
        )

        return merged

    def weighted(
        self,
        image_clusters: pd.DataFrame,
        text_clusters: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Weighted: Weighted combination of cluster membership scores.

        This is a balanced approach that allows tuning the relative importance
        of image vs text evidence.

        Args:
            image_clusters: Image pipeline cluster assignments
            text_clusters: Text pipeline cluster assignments

        Returns:
            DataFrame with weighted scores
        """
        img_df = self._prepare_clusters(image_clusters, 'image')
        txt_df = self._prepare_clusters(text_clusters, 'text')

        # Outer join to get all users
        merged = img_df.merge(txt_df, on='user_id', how='outer')

        # Fill NaN scores with 0
        merged['score_image'] = merged['score_image'].fillna(0)
        merged['score_text'] = merged['score_text'].fillna(0)

        # Compute weighted score
        merged['final_score'] = (
            self.weight_image * merged['score_image'] +
            self.weight_text * merged['score_text']
        )

        # Add evidence column
        def get_evidence(row):
            has_image = row['score_image'] > 0
            has_text = row['score_text'] > 0
            if has_image and has_text:
                return 'both_modalities'
            elif has_image:
                return 'image_only'
            else:
                return 'text_only'

        merged['evidence'] = merged.apply(get_evidence, axis=1)

        logger.info(
            f"Weighted ({self.weight_image:.1f}/{self.weight_text:.1f}): "
            f"{len(img_df)} image + {len(txt_df)} text → {len(merged)} users"
        )

        return merged

    def apply(
        self,
        image_clusters: pd.DataFrame,
        text_clusters: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Apply the configured intersection rule.

        Args:
            image_clusters: Image pipeline cluster assignments
            text_clusters: Text pipeline cluster assignments

        Returns:
            DataFrame with final cluster assignments
        """
        logger.info(f"Applying intersection rule: {self.rule}")

        if self.rule == 'strict_and':
            result = self.strict_and(image_clusters, text_clusters)
        elif self.rule == 'relaxed_or':
            result = self.relaxed_or(image_clusters, text_clusters)
        elif self.rule == 'weighted':
            result = self.weighted(image_clusters, text_clusters)
        else:
            raise ValueError(f"Unknown rule: {self.rule}")

        # Sort by final score descending
        result = result.sort_values('final_score', ascending=False)

        return result

    def create_final_clusters(
        self,
        intersection_df: pd.DataFrame,
        image_clusters: pd.DataFrame,
        text_clusters: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create final cluster assignments from intersection results.

        This assigns users to unified cluster IDs based on their image and
        text cluster memberships.

        Args:
            intersection_df: Result from apply()
            image_clusters: Original image cluster assignments
            text_clusters: Original text cluster assignments

        Returns:
            DataFrame with final cluster assignments
        """
        if len(intersection_df) == 0:
            return pd.DataFrame()

        # Create unified cluster ID based on image-text cluster pair
        def create_cluster_key(row):
            img_id = row.get('cluster_id_image', 'none')
            txt_id = row.get('cluster_id_text', 'none')
            if pd.isna(img_id):
                img_id = 'none'
            if pd.isna(txt_id):
                txt_id = 'none'
            return f"img{img_id}_txt{txt_id}"

        result = intersection_df.copy()
        result['cluster_key'] = result.apply(create_cluster_key, axis=1)

        # Map cluster keys to integer IDs
        unique_keys = result['cluster_key'].unique()
        key_to_id = {k: i for i, k in enumerate(unique_keys)}
        result['final_cluster_id'] = result['cluster_key'].map(key_to_id)

        # Filter by minimum cluster size
        cluster_sizes = result.groupby('final_cluster_id').size()
        valid_clusters = cluster_sizes[cluster_sizes >= self.min_cluster_size].index
        result = result[result['final_cluster_id'].isin(valid_clusters)]

        logger.info(
            f"Created {len(valid_clusters)} final clusters "
            f"(min size: {self.min_cluster_size})"
        )

        return result

    def get_statistics(self, result_df: pd.DataFrame) -> dict:
        """
        Compute statistics about intersection results.

        Args:
            result_df: Result from apply()

        Returns:
            Dict with intersection statistics
        """
        stats = {
            'rule': self.rule,
            'weight_image': self.weight_image,
            'weight_text': self.weight_text,
            'min_cluster_size': self.min_cluster_size,
            'total_users': len(result_df)
        }

        if len(result_df) > 0 and 'evidence' in result_df.columns:
            evidence_counts = result_df['evidence'].value_counts().to_dict()
            stats['evidence_breakdown'] = evidence_counts
            stats['users_both_modalities'] = evidence_counts.get('both_modalities', 0)
            stats['users_image_only'] = evidence_counts.get('image_only', 0)
            stats['users_text_only'] = evidence_counts.get('text_only', 0)

        if len(result_df) > 0 and 'final_score' in result_df.columns:
            stats['avg_final_score'] = result_df['final_score'].mean()
            stats['max_final_score'] = result_df['final_score'].max()
            stats['min_final_score'] = result_df['final_score'].min()

        return stats
