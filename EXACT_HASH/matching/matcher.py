"""
Exact Matcher for EXACT_HASH pipeline.

Finds byte-identical images by grouping on cryptographic hash.
Any match has similarity = 1.0 (perfect match).
"""

from collections import defaultdict
from datetime import timedelta
from itertools import combinations
from typing import Dict, List, Tuple, Optional

import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ExactMatcher:
    """
    Find byte-identical images by hash grouping.

    Groups images with identical cryptographic hashes and generates
    pairwise matches for coordination detection.
    """

    def __init__(
        self,
        time_window_hours: Optional[float] = 48,
        min_copies: int = 2
    ):
        """
        Initialize the matcher.

        Args:
            time_window_hours: Maximum time difference between posts (None to disable)
            min_copies: Minimum copies of an image to consider (default: 2)
        """
        self.time_window = timedelta(hours=time_window_hours) if time_window_hours else None
        self.min_copies = min_copies
        self._stats = {}

    def find_duplicates(self, hashes_df: pd.DataFrame) -> pd.DataFrame:
        """
        Group images by identical hash.

        Args:
            hashes_df: DataFrame with columns: media_id, user_id, timestamp_utc, hash

        Returns:
            DataFrame with columns: hash, media_ids, user_ids, timestamps, copy_count
        """
        # Ensure timestamp is datetime
        df = hashes_df.copy()
        df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])

        # Group by hash
        groups = df.groupby('hash').agg({
            'media_id': list,
            'user_id': list,
            'timestamp_utc': list,
            'image_path': 'first'  # Keep one path as reference
        }).reset_index()

        # Add copy count
        groups['copy_count'] = groups['media_id'].apply(len)

        # Filter by minimum copies
        groups = groups[groups['copy_count'] >= self.min_copies].copy()

        logger.info(
            f"Found {len(groups)} duplicate groups with >= {self.min_copies} copies"
        )

        return groups.reset_index(drop=True)

    def to_pairwise_matches(self, duplicate_groups_df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert duplicate groups to pairwise matches.

        Args:
            duplicate_groups_df: DataFrame from find_duplicates()

        Returns:
            DataFrame with image pairs: image_id_1, image_id_2, user_id_1, user_id_2,
                                        similarity, hash, time_diff_hours
        """
        matches = []

        for _, group in duplicate_groups_df.iterrows():
            media_ids = group['media_id']
            user_ids = group['user_id']
            timestamps = group['timestamp_utc']
            hash_value = group['hash']

            # Generate all pairs within this duplicate group
            for i, j in combinations(range(len(media_ids)), 2):
                # Skip same user (self-coordination not meaningful)
                if user_ids[i] == user_ids[j]:
                    continue

                # Calculate time difference
                time_diff = abs(timestamps[i] - timestamps[j])
                time_diff_hours = time_diff.total_seconds() / 3600

                # Apply time window filter if set
                if self.time_window and time_diff > self.time_window:
                    continue

                matches.append({
                    'image_id_1': media_ids[i],
                    'image_id_2': media_ids[j],
                    'user_id_1': str(user_ids[i]),
                    'user_id_2': str(user_ids[j]),
                    'similarity': 1.0,  # Exact match = perfect similarity
                    'hash': hash_value,
                    'time_diff_hours': time_diff_hours,
                    'timestamp_1': str(timestamps[i]),
                    'timestamp_2': str(timestamps[j])
                })

        if not matches:
            return pd.DataFrame(columns=[
                'image_id_1', 'image_id_2', 'user_id_1', 'user_id_2',
                'similarity', 'hash', 'time_diff_hours', 'timestamp_1', 'timestamp_2'
            ])

        matches_df = pd.DataFrame(matches)
        logger.info(f"Generated {len(matches_df)} pairwise matches")

        return matches_df

    def aggregate_to_user_pairs(
        self,
        matches_df: pd.DataFrame,
        min_match_count: int = 2
    ) -> pd.DataFrame:
        """
        Aggregate image-level matches to user-level pairs.

        Args:
            matches_df: DataFrame from to_pairwise_matches()
            min_match_count: Minimum shared images for user pair

        Returns:
            DataFrame with user pairs: user_a, user_b, match_count, avg_similarity
        """
        if matches_df.empty:
            return pd.DataFrame(columns=[
                'user_a', 'user_b', 'match_count', 'avg_similarity',
                'max_similarity', 'min_similarity'
            ])

        # Aggregate by user pair
        user_stats: Dict[Tuple[str, str], List[float]] = defaultdict(list)

        for _, row in matches_df.iterrows():
            # Canonical order (sorted)
            user_a, user_b = sorted([row['user_id_1'], row['user_id_2']])
            user_stats[(user_a, user_b)].append(row['similarity'])

        # Build user pairs DataFrame
        user_pairs = []
        for (user_a, user_b), similarities in user_stats.items():
            if len(similarities) < min_match_count:
                continue

            user_pairs.append({
                'user_a': user_a,
                'user_b': user_b,
                'match_count': len(similarities),
                'avg_similarity': sum(similarities) / len(similarities),
                'max_similarity': max(similarities),
                'min_similarity': min(similarities)
            })

        if not user_pairs:
            return pd.DataFrame(columns=[
                'user_a', 'user_b', 'match_count', 'avg_similarity',
                'max_similarity', 'min_similarity'
            ])

        user_pairs_df = pd.DataFrame(user_pairs)
        user_pairs_df = user_pairs_df.sort_values(
            ['match_count', 'avg_similarity'],
            ascending=[False, False]
        )

        logger.info(
            f"Aggregated to {len(user_pairs_df)} user pairs "
            f"(min_match_count={min_match_count})"
        )

        return user_pairs_df.reset_index(drop=True)

    def get_stats(self, duplicate_groups_df: pd.DataFrame) -> dict:
        """
        Get statistics about duplicate detection.

        Args:
            duplicate_groups_df: DataFrame from find_duplicates()

        Returns:
            Statistics dictionary
        """
        if duplicate_groups_df.empty:
            return {
                'duplicate_image_groups': 0,
                'total_duplicate_copies': 0,
                'users_with_duplicates': 0,
                'avg_copies_per_image': 0,
                'max_copies_single_image': 0
            }

        total_groups = len(duplicate_groups_df)
        total_copies = duplicate_groups_df['copy_count'].sum()

        # Count unique users with duplicates
        unique_users = set()
        for users in duplicate_groups_df['user_id']:
            unique_users.update(users)

        return {
            'duplicate_image_groups': total_groups,
            'total_duplicate_copies': int(total_copies),
            'users_with_duplicates': len(unique_users),
            'avg_copies_per_image': float(duplicate_groups_df['copy_count'].mean()),
            'max_copies_single_image': int(duplicate_groups_df['copy_count'].max()),
            'min_copies_threshold': self.min_copies,
            'time_window_hours': self.time_window.total_seconds() / 3600 if self.time_window else None
        }

    def __repr__(self) -> str:
        tw = f"{self.time_window.total_seconds()/3600}h" if self.time_window else "None"
        return f"ExactMatcher(time_window={tw}, min_copies={self.min_copies})"


__all__ = ['ExactMatcher']
