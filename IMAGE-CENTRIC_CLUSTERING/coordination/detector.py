"""
Coordination Detector for IMAGE-CENTRIC_CLUSTERING pipeline.

Detects coordinated users by finding pairs that share multiple image clusters.
Uses set intersection for efficient pair detection and connected components
for grouping coordinated users into communities.
"""

import json
import pandas as pd
import numpy as np
from itertools import combinations
from typing import Dict, Set, List, Tuple
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class CoordinationDetector:
    """
    Detect coordinated users via shared cluster membership.

    Users are considered coordinated if they share images in at least
    `min_shared_clusters` clusters.
    """

    def __init__(self, min_shared_clusters: int = 2):
        """
        Initialize CoordinationDetector.

        Args:
            min_shared_clusters: Minimum number of clusters two users must
                                share to be considered coordinated.
                                - 2: Loose threshold (more pairs)
                                - 3: Moderate threshold
                                - 5: Strict threshold (fewer, confident pairs)
        """
        self.min_shared_clusters = min_shared_clusters
        self.stats_ = None

    def find_coordinated_pairs(
        self,
        user_clusters: Dict[str, Set[int]]
    ) -> pd.DataFrame:
        """
        Find all user pairs sharing >= min_shared_clusters.

        Args:
            user_clusters: Dictionary mapping user_id to set of cluster_ids

        Returns:
            DataFrame with columns:
            - user_a: First user ID
            - user_b: Second user ID
            - shared_clusters: List of shared cluster IDs
            - shared_count: Number of shared clusters
        """
        logger.info(
            f"Finding coordinated pairs (min_shared_clusters={self.min_shared_clusters})"
        )

        users = list(user_clusters.keys())
        n_users = len(users)
        logger.info(f"Analyzing {n_users} users")

        if n_users < 2:
            logger.warning("Less than 2 users, no pairs possible")
            return pd.DataFrame(columns=[
                'user_a', 'user_b', 'shared_clusters', 'shared_count'
            ])

        # Find coordinated pairs
        coordinated_pairs = []
        n_pairs_checked = 0
        total_pairs = n_users * (n_users - 1) // 2

        # Use combinations for efficient pair iteration
        for user_a, user_b in combinations(users, 2):
            clusters_a = user_clusters[user_a]
            clusters_b = user_clusters[user_b]

            # Find shared clusters
            shared = clusters_a & clusters_b

            if len(shared) >= self.min_shared_clusters:
                coordinated_pairs.append({
                    'user_a': user_a,
                    'user_b': user_b,
                    'shared_clusters': sorted(list(shared)),
                    'shared_count': len(shared)
                })

            n_pairs_checked += 1

            # Log progress for large datasets
            if n_pairs_checked % 100000 == 0:
                logger.info(
                    f"Checked {n_pairs_checked}/{total_pairs} pairs "
                    f"({100*n_pairs_checked/total_pairs:.1f}%)"
                )

        logger.info(
            f"Found {len(coordinated_pairs)} coordinated pairs "
            f"out of {total_pairs} possible pairs"
        )

        if not coordinated_pairs:
            return pd.DataFrame(columns=[
                'user_a', 'user_b', 'shared_clusters', 'shared_count'
            ])

        df = pd.DataFrame(coordinated_pairs)

        # Sort by shared_count descending
        df = df.sort_values('shared_count', ascending=False).reset_index(drop=True)

        return df

    def group_coordinated_users(
        self,
        pairs_df: pd.DataFrame
    ) -> List[List[str]]:
        """
        Group coordinated pairs into communities using connected components.

        If A-B and B-C are coordinated pairs, they form a group {A, B, C}.

        Args:
            pairs_df: DataFrame with user_a, user_b columns

        Returns:
            List of user groups (each group is a sorted list of user_ids)
        """
        if len(pairs_df) == 0:
            return []

        # Build adjacency list
        graph = defaultdict(set)
        for _, row in pairs_df.iterrows():
            user_a = row['user_a']
            user_b = row['user_b']
            graph[user_a].add(user_b)
            graph[user_b].add(user_a)

        # Find connected components using BFS
        visited = set()
        groups = []

        for start_user in graph:
            if start_user in visited:
                continue

            # BFS from this user
            component = []
            queue = [start_user]
            visited.add(start_user)

            while queue:
                user = queue.pop(0)
                component.append(user)

                for neighbor in graph[user]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)

            groups.append(sorted(component))

        # Sort groups by size (largest first)
        groups.sort(key=lambda g: len(g), reverse=True)

        logger.info(f"Found {len(groups)} connected components (user groups)")

        return groups

    def compute_stats(
        self,
        pairs_df: pd.DataFrame,
        groups: List[List[str]],
        user_clusters: Dict[str, Set[int]]
    ) -> Dict:
        """
        Compute coordination statistics.

        Args:
            pairs_df: DataFrame with coordinated pairs
            groups: List of user groups
            user_clusters: Original user-cluster mapping

        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_users': len(user_clusters),
            'total_coordinated_pairs': len(pairs_df),
            'total_groups': len(groups),
            'min_shared_clusters_threshold': self.min_shared_clusters,
        }

        if len(pairs_df) > 0:
            stats['avg_shared_clusters'] = float(pairs_df['shared_count'].mean())
            stats['max_shared_clusters'] = int(pairs_df['shared_count'].max())
            stats['min_shared_clusters_found'] = int(pairs_df['shared_count'].min())

            # Unique coordinated users
            coordinated_users = set(pairs_df['user_a']) | set(pairs_df['user_b'])
            stats['coordinated_users'] = len(coordinated_users)
            stats['coordination_rate'] = len(coordinated_users) / len(user_clusters)
        else:
            stats['avg_shared_clusters'] = 0.0
            stats['max_shared_clusters'] = 0
            stats['min_shared_clusters_found'] = 0
            stats['coordinated_users'] = 0
            stats['coordination_rate'] = 0.0

        if groups:
            group_sizes = [len(g) for g in groups]
            stats['largest_group_size'] = max(group_sizes)
            stats['avg_group_size'] = float(np.mean(group_sizes))
            stats['singleton_groups'] = sum(1 for s in group_sizes if s == 1)
        else:
            stats['largest_group_size'] = 0
            stats['avg_group_size'] = 0.0
            stats['singleton_groups'] = 0

        self.stats_ = stats
        return stats

    def get_stats(self) -> Dict:
        """Get coordination statistics."""
        if self.stats_ is None:
            raise RuntimeError("Must call compute_stats() first")
        return self.stats_

    def __repr__(self) -> str:
        return f"CoordinationDetector(min_shared_clusters={self.min_shared_clusters})"


def load_user_clusters(path: str) -> Dict[str, Set[int]]:
    """
    Load user_clusters from JSON file.

    Args:
        path: Path to user_clusters.json

    Returns:
        Dictionary mapping user_id to set of cluster_ids
    """
    with open(path, 'r') as f:
        data = json.load(f)

    # Convert lists back to sets
    user_clusters = {
        user_id: set(cluster_ids)
        for user_id, cluster_ids in data.items()
    }

    return user_clusters
