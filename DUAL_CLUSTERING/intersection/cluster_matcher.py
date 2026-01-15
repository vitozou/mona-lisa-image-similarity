"""
Cluster Matcher for M4 Dual Clustering Pipeline

Matches clusters between image and text pipelines based on user overlap.
This enables us to understand which image clusters correspond to which
text clusters, and identify truly multi-modal coordinated groups.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Set, Tuple, Optional
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class ClusterMatcher:
    """
    Matches clusters between image and text pipelines based on user overlap.

    When two separate clustering runs produce different cluster assignments,
    this class helps identify which clusters from each modality correspond
    to each other (i.e., contain overlapping users).
    """

    def __init__(
        self,
        overlap_threshold: float = 0.5,
        overlap_metric: str = 'jaccard'
    ):
        """
        Initialize the cluster matcher.

        Args:
            overlap_threshold: Minimum overlap score to consider clusters as matching
            overlap_metric: Metric for computing overlap ('jaccard', 'overlap_coef', 'dice')
        """
        self.overlap_threshold = overlap_threshold
        self.overlap_metric = overlap_metric

        logger.info(
            f"Initialized ClusterMatcher: threshold={overlap_threshold}, "
            f"metric={overlap_metric}"
        )

    def _get_cluster_users(self, clusters_df: pd.DataFrame) -> Dict[int, Set[str]]:
        """
        Extract user sets for each cluster.

        Args:
            clusters_df: DataFrame with columns ['user_id', 'cluster_id']

        Returns:
            Dict mapping cluster_id to set of user_ids
        """
        cluster_users = defaultdict(set)
        for _, row in clusters_df.iterrows():
            cluster_users[row['cluster_id']].add(str(row['user_id']))
        return dict(cluster_users)

    def compute_overlap(
        self,
        users_a: Set[str],
        users_b: Set[str]
    ) -> float:
        """
        Compute overlap between two user sets.

        Args:
            users_a: First set of user IDs
            users_b: Second set of user IDs

        Returns:
            Overlap score based on the configured metric
        """
        if not users_a or not users_b:
            return 0.0

        intersection = len(users_a & users_b)

        if self.overlap_metric == 'jaccard':
            # Jaccard similarity: |A ∩ B| / |A ∪ B|
            union = len(users_a | users_b)
            return intersection / union if union > 0 else 0.0

        elif self.overlap_metric == 'overlap_coef':
            # Overlap coefficient: |A ∩ B| / min(|A|, |B|)
            min_size = min(len(users_a), len(users_b))
            return intersection / min_size if min_size > 0 else 0.0

        elif self.overlap_metric == 'dice':
            # Dice coefficient: 2 * |A ∩ B| / (|A| + |B|)
            total = len(users_a) + len(users_b)
            return 2 * intersection / total if total > 0 else 0.0

        else:
            raise ValueError(f"Unknown overlap metric: {self.overlap_metric}")

    def match_clusters(
        self,
        image_clusters_df: pd.DataFrame,
        text_clusters_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Find matching cluster pairs between image and text pipelines.

        Args:
            image_clusters_df: DataFrame with columns ['user_id', 'cluster_id', ...]
            text_clusters_df: DataFrame with columns ['user_id', 'cluster_id', ...]

        Returns:
            DataFrame with columns:
                - image_cluster_id: Cluster ID from image pipeline
                - text_cluster_id: Cluster ID from text pipeline
                - overlap_score: Overlap between the clusters
                - shared_users: Number of users in both clusters
                - image_cluster_size: Size of image cluster
                - text_cluster_size: Size of text cluster
        """
        logger.info("Matching clusters between image and text pipelines...")

        # Extract user sets for each cluster
        image_cluster_users = self._get_cluster_users(image_clusters_df)
        text_cluster_users = self._get_cluster_users(text_clusters_df)

        logger.info(
            f"Image pipeline: {len(image_cluster_users)} clusters, "
            f"Text pipeline: {len(text_cluster_users)} clusters"
        )

        # Find all matching pairs
        matches = []
        for img_cluster_id, img_users in image_cluster_users.items():
            for txt_cluster_id, txt_users in text_cluster_users.items():
                overlap = self.compute_overlap(img_users, txt_users)

                if overlap >= self.overlap_threshold:
                    shared_users = img_users & txt_users
                    matches.append({
                        'image_cluster_id': img_cluster_id,
                        'text_cluster_id': txt_cluster_id,
                        'overlap_score': overlap,
                        'shared_users': len(shared_users),
                        'image_cluster_size': len(img_users),
                        'text_cluster_size': len(txt_users)
                    })

        matches_df = pd.DataFrame(matches)

        if len(matches_df) > 0:
            # Sort by overlap score descending
            matches_df = matches_df.sort_values('overlap_score', ascending=False)
            logger.info(f"Found {len(matches_df)} matching cluster pairs")
        else:
            logger.warning("No matching cluster pairs found above threshold")

        return matches_df

    def get_best_matches(
        self,
        matches_df: pd.DataFrame,
        strategy: str = 'greedy'
    ) -> pd.DataFrame:
        """
        Select best 1-to-1 cluster matches.

        Args:
            matches_df: DataFrame from match_clusters()
            strategy: Matching strategy ('greedy', 'optimal')

        Returns:
            DataFrame with best 1-to-1 matches only
        """
        if len(matches_df) == 0:
            return matches_df

        if strategy == 'greedy':
            # Greedy: pick best match for each cluster, no duplicates
            used_image = set()
            used_text = set()
            best_matches = []

            for _, row in matches_df.iterrows():
                img_id = row['image_cluster_id']
                txt_id = row['text_cluster_id']

                if img_id not in used_image and txt_id not in used_text:
                    best_matches.append(row)
                    used_image.add(img_id)
                    used_text.add(txt_id)

            return pd.DataFrame(best_matches)

        elif strategy == 'optimal':
            # Hungarian algorithm for optimal bipartite matching
            # (requires scipy)
            try:
                from scipy.optimize import linear_sum_assignment
            except ImportError:
                logger.warning(
                    "scipy not available, falling back to greedy matching"
                )
                return self.get_best_matches(matches_df, strategy='greedy')

            # Build cost matrix (negative overlap for minimization)
            image_ids = matches_df['image_cluster_id'].unique()
            text_ids = matches_df['text_cluster_id'].unique()

            img_to_idx = {v: i for i, v in enumerate(image_ids)}
            txt_to_idx = {v: i for i, v in enumerate(text_ids)}

            cost_matrix = np.zeros((len(image_ids), len(text_ids)))
            for _, row in matches_df.iterrows():
                i = img_to_idx[row['image_cluster_id']]
                j = txt_to_idx[row['text_cluster_id']]
                cost_matrix[i, j] = -row['overlap_score']  # Negative for min

            # Solve assignment problem
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            # Extract best matches
            best_matches = []
            for i, j in zip(row_ind, col_ind):
                if cost_matrix[i, j] < 0:  # Has actual overlap
                    img_id = image_ids[i]
                    txt_id = text_ids[j]
                    match_row = matches_df[
                        (matches_df['image_cluster_id'] == img_id) &
                        (matches_df['text_cluster_id'] == txt_id)
                    ].iloc[0]
                    best_matches.append(match_row)

            return pd.DataFrame(best_matches)

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def get_unmatched_clusters(
        self,
        image_clusters_df: pd.DataFrame,
        text_clusters_df: pd.DataFrame,
        matches_df: pd.DataFrame
    ) -> Tuple[List[int], List[int]]:
        """
        Find clusters that have no match in the other modality.

        Args:
            image_clusters_df: Image cluster assignments
            text_clusters_df: Text cluster assignments
            matches_df: Matched cluster pairs

        Returns:
            Tuple of (unmatched_image_cluster_ids, unmatched_text_cluster_ids)
        """
        all_image_clusters = set(image_clusters_df['cluster_id'].unique())
        all_text_clusters = set(text_clusters_df['cluster_id'].unique())

        if len(matches_df) > 0:
            matched_image = set(matches_df['image_cluster_id'].unique())
            matched_text = set(matches_df['text_cluster_id'].unique())
        else:
            matched_image = set()
            matched_text = set()

        unmatched_image = list(all_image_clusters - matched_image)
        unmatched_text = list(all_text_clusters - matched_text)

        logger.info(
            f"Unmatched clusters: {len(unmatched_image)} image, "
            f"{len(unmatched_text)} text"
        )

        return unmatched_image, unmatched_text

    def get_statistics(
        self,
        image_clusters_df: pd.DataFrame,
        text_clusters_df: pd.DataFrame,
        matches_df: pd.DataFrame
    ) -> Dict:
        """
        Compute statistics about cluster matching.

        Returns:
            Dict with matching statistics
        """
        unmatched_img, unmatched_txt = self.get_unmatched_clusters(
            image_clusters_df, text_clusters_df, matches_df
        )

        stats = {
            'total_image_clusters': image_clusters_df['cluster_id'].nunique(),
            'total_text_clusters': text_clusters_df['cluster_id'].nunique(),
            'matched_pairs': len(matches_df),
            'unmatched_image_clusters': len(unmatched_img),
            'unmatched_text_clusters': len(unmatched_txt),
            'overlap_threshold': self.overlap_threshold,
            'overlap_metric': self.overlap_metric
        }

        if len(matches_df) > 0:
            stats['avg_overlap_score'] = matches_df['overlap_score'].mean()
            stats['max_overlap_score'] = matches_df['overlap_score'].max()
            stats['min_overlap_score'] = matches_df['overlap_score'].min()

        return stats
