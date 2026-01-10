"""
Hamming Distance Matcher for perceptual hash similarity search.

Finds similar images by comparing perceptual hashes using Hamming distance
within a configurable time window.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging
from tqdm import tqdm

from .utils import (
    hamming_distance,
    hamming_to_similarity,
    add_date_key,
    group_hashes_by_date,
    get_date_range,
    parse_timestamp,
    compute_time_diff,
    filter_self_matches,
    filter_same_user_matches,
    deduplicate_image_pairs
)

logger = logging.getLogger(__name__)


class HammingMatcher:
    """
    Find similar images using Hamming distance on perceptual hashes.

    Uses date-sharded indices for efficient temporal filtering.
    """

    def __init__(self, max_distance: int = 10, hash_bits: int = 64):
        """
        Initialize HammingMatcher.

        Args:
            max_distance: Maximum Hamming distance to consider a match.
                         Lower = stricter matching. For 64-bit hashes:
                         - 0: Identical images
                         - 1-5: Very similar (minor edits)
                         - 6-10: Similar (cropping, compression)
                         - 11-15: Somewhat similar
                         - >15: Likely different images
            hash_bits: Number of bits in the hash (64 for hash_size=8,
                      256 for hash_size=16)
        """
        self.max_distance = max_distance
        self.hash_bits = hash_bits
        logger.info(
            f"HammingMatcher initialized: max_distance={max_distance}, "
            f"hash_bits={hash_bits}"
        )

    def build_day_index(self, day_df: pd.DataFrame) -> Dict:
        """
        Build lookup index for one day's hashes.

        Args:
            day_df: DataFrame with hash records for a single day

        Returns:
            Dictionary with hash data for fast lookup:
            {
                'media_ids': List[str],
                'user_ids': List[str],
                'timestamps': List[str],
                'hash_ints': np.ndarray,
                'image_paths': List[str]
            }
        """
        return {
            'media_ids': day_df['media_id'].tolist(),
            'user_ids': day_df['user_id'].tolist(),
            'timestamps': day_df['timestamp_utc'].tolist(),
            'hash_ints': day_df['hash_int'].values.astype(np.uint64) if day_df['hash_int'].dtype != object else day_df['hash_int'].apply(int).values,
            'image_paths': day_df['image_path'].tolist() if 'image_path' in day_df.columns else []
        }

    def build_all_indices(self, hashes_df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Build day-sharded indices for all hashes.

        Args:
            hashes_df: DataFrame with all hash records

        Returns:
            Dictionary mapping date_key to day index
        """
        logger.info("Building day-sharded indices...")

        # Add date_key if not present
        if 'date_key' not in hashes_df.columns:
            hashes_df = add_date_key(hashes_df)

        # Group by date
        date_groups = group_hashes_by_date(hashes_df)

        # Build index for each day
        day_indices = {}
        for date_key, day_df in date_groups.items():
            day_indices[date_key] = self.build_day_index(day_df)

        logger.info(f"Built indices for {len(day_indices)} days")
        return day_indices

    def query_single(
        self,
        query_hash: int,
        query_ts: str,
        query_media_id: str,
        query_user_id: str,
        day_indices: Dict[str, Dict],
        window_hours: int = 48
    ) -> List[Tuple[str, int, str, str, float]]:
        """
        Find matches for a single query hash within time window.

        Args:
            query_hash: Query hash as integer
            query_ts: Query timestamp string
            query_media_id: Query image ID
            query_user_id: Query user ID
            day_indices: Pre-built day indices
            window_hours: Time window in hours

        Returns:
            List of tuples: (media_id, hamming_dist, user_id, timestamp, time_diff_hours)
        """
        # Parse query timestamp to get date range
        query_dt = parse_timestamp(query_ts)
        if query_dt is None:
            return []

        query_date = query_dt.strftime('%Y-%m-%d')
        date_keys = get_date_range(query_date, window_hours)

        matches = []

        for date_key in date_keys:
            if date_key not in day_indices:
                continue

            day_idx = day_indices[date_key]
            hash_ints = day_idx['hash_ints']
            media_ids = day_idx['media_ids']
            user_ids = day_idx['user_ids']
            timestamps = day_idx['timestamps']

            # Compute Hamming distances for all hashes in this day
            for i, candidate_hash in enumerate(hash_ints):
                # Skip self
                if media_ids[i] == query_media_id:
                    continue

                # Skip same user
                if user_ids[i] == query_user_id:
                    continue

                dist = hamming_distance(query_hash, int(candidate_hash))

                if dist <= self.max_distance:
                    # Check time window
                    time_diff = compute_time_diff(query_ts, timestamps[i])
                    if time_diff is not None and time_diff <= window_hours:
                        matches.append((
                            media_ids[i],
                            dist,
                            user_ids[i],
                            timestamps[i],
                            time_diff
                        ))

        return matches

    def find_similar_pairs(
        self,
        hashes_df: pd.DataFrame,
        window_hours: int = 48,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Find all similar image pairs.

        Args:
            hashes_df: DataFrame with hash records
            window_hours: Time window in hours for matches
            show_progress: Show progress bar

        Returns:
            DataFrame with columns:
                image_id_1, image_id_2, hamming_distance, similarity,
                user_id_1, user_id_2, timestamp_1, timestamp_2, time_diff_hours
        """
        logger.info(
            f"Finding similar pairs: max_distance={self.max_distance}, "
            f"window_hours={window_hours}"
        )

        # Build indices
        day_indices = self.build_all_indices(hashes_df)

        # Add date_key if not present
        if 'date_key' not in hashes_df.columns:
            hashes_df = add_date_key(hashes_df)

        # Track pairs to avoid duplicates (A,B) and (B,A)
        seen_pairs = set()
        all_matches = []

        iterator = hashes_df.iterrows()
        if show_progress:
            iterator = tqdm(
                iterator,
                total=len(hashes_df),
                desc="Finding matches"
            )

        for idx, row in iterator:
            query_hash = int(row['hash_int'])
            query_ts = row['timestamp_utc']
            query_media_id = row['media_id']
            query_user_id = row['user_id']

            matches = self.query_single(
                query_hash=query_hash,
                query_ts=query_ts,
                query_media_id=query_media_id,
                query_user_id=query_user_id,
                day_indices=day_indices,
                window_hours=window_hours
            )

            for match_media_id, dist, match_user_id, match_ts, time_diff in matches:
                # Create canonical pair key
                pair_key = tuple(sorted([query_media_id, match_media_id]))

                if pair_key in seen_pairs:
                    continue

                seen_pairs.add(pair_key)

                all_matches.append({
                    'image_id_1': query_media_id,
                    'image_id_2': match_media_id,
                    'hamming_distance': dist,
                    'similarity': hamming_to_similarity(dist, self.hash_bits),
                    'user_id_1': query_user_id,
                    'user_id_2': match_user_id,
                    'timestamp_1': query_ts,
                    'timestamp_2': match_ts,
                    'time_diff_hours': time_diff
                })

        logger.info(f"Found {len(all_matches)} unique pairs")

        if not all_matches:
            # Return empty DataFrame with correct columns
            return pd.DataFrame(columns=[
                'image_id_1', 'image_id_2', 'hamming_distance', 'similarity',
                'user_id_1', 'user_id_2', 'timestamp_1', 'timestamp_2', 'time_diff_hours'
            ])

        df = pd.DataFrame(all_matches)

        # Sort by hamming distance (most similar first)
        df = df.sort_values('hamming_distance').reset_index(drop=True)

        return df

    def __repr__(self) -> str:
        return (
            f"HammingMatcher(max_distance={self.max_distance}, "
            f"hash_bits={self.hash_bits})"
        )
