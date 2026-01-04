"""
Utility functions for Hamming distance matching.

Provides functions for:
- Hamming distance computation
- Date/time handling for temporal filtering
- Deduplication of image pairs
- Loading hash shards
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def hamming_distance(hash1: int, hash2: int) -> int:
    """
    Compute Hamming distance between two hash integers.

    The Hamming distance is the number of differing bits between two hashes.

    Args:
        hash1: First hash as integer
        hash2: Second hash as integer

    Returns:
        Number of differing bits
    """
    xor = hash1 ^ hash2
    return bin(xor).count('1')


def hamming_to_similarity(distance: int, hash_bits: int = 64) -> float:
    """
    Convert Hamming distance to similarity score (0-1).

    Args:
        distance: Hamming distance (number of differing bits)
        hash_bits: Total bits in hash (64 or 256)

    Returns:
        Similarity score where 1.0 = identical, 0.0 = completely different
    """
    return 1.0 - (distance / hash_bits)


def parse_timestamp(ts_str: str) -> Optional[datetime]:
    """
    Parse timestamp string to datetime object.

    Handles multiple formats commonly found in scraper output.

    Args:
        ts_str: Timestamp string

    Returns:
        datetime object or None if parsing fails
    """
    formats = [
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%dT%H:%M:%S',
        '%Y-%m-%d %H:%M:%S.%f',
        '%Y-%m-%dT%H:%M:%S.%f',
        '%Y-%m-%d',
    ]

    for fmt in formats:
        try:
            return datetime.strptime(str(ts_str), fmt)
        except (ValueError, TypeError):
            continue

    return None


def add_date_key(df: pd.DataFrame, timestamp_col: str = 'timestamp_utc') -> pd.DataFrame:
    """
    Add date_key column (YYYY-MM-DD) from timestamp.

    Args:
        df: DataFrame with timestamp column
        timestamp_col: Name of timestamp column

    Returns:
        DataFrame with added date_key column
    """
    df = df.copy()

    def extract_date(ts):
        parsed = parse_timestamp(str(ts))
        if parsed:
            return parsed.strftime('%Y-%m-%d')
        return 'unknown'

    df['date_key'] = df[timestamp_col].apply(extract_date)
    return df


def group_hashes_by_date(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Group hash records by date_key.

    Args:
        df: DataFrame with date_key column

    Returns:
        Dictionary mapping date_key to DataFrame subset
    """
    if 'date_key' not in df.columns:
        df = add_date_key(df)

    groups = {}
    for date_key, group_df in df.groupby('date_key'):
        groups[date_key] = group_df.reset_index(drop=True)

    return groups


def get_date_range(date_key: str, window_hours: int = 48) -> List[str]:
    """
    Get list of date_keys within time window.

    For a 48-hour window, returns dates: [day-1, day, day+1]

    Args:
        date_key: Center date in YYYY-MM-DD format
        window_hours: Time window in hours

    Returns:
        List of date_keys to search
    """
    try:
        center_date = datetime.strptime(date_key, '%Y-%m-%d')
    except ValueError:
        return [date_key]

    # Calculate days to include (window_hours / 24, rounded up)
    days_range = (window_hours // 24) + 1

    date_keys = []
    for delta in range(-days_range, days_range + 1):
        d = center_date + timedelta(days=delta)
        date_keys.append(d.strftime('%Y-%m-%d'))

    return date_keys


def deduplicate_image_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate image pairs, keeping the one with lowest Hamming distance.

    Ensures (A, B) and (B, A) are treated as the same pair.

    Args:
        df: DataFrame with image_id_1, image_id_2, hamming_distance columns

    Returns:
        Deduplicated DataFrame
    """
    if len(df) == 0:
        return df

    df = df.copy()

    # Create canonical pair identifier (sorted)
    df['pair_key'] = df.apply(
        lambda row: tuple(sorted([row['image_id_1'], row['image_id_2']])),
        axis=1
    )

    # Keep pair with minimum Hamming distance
    df = df.sort_values('hamming_distance')
    df = df.drop_duplicates(subset='pair_key', keep='first')
    df = df.drop(columns=['pair_key'])

    return df.reset_index(drop=True)


def load_hashes(hashes_dir: Path) -> pd.DataFrame:
    """
    Load all hash shards into a single DataFrame.

    Args:
        hashes_dir: Directory containing hashes_*.parquet files

    Returns:
        Combined DataFrame with all hash records
    """
    hashes_dir = Path(hashes_dir)

    # Find all shard files
    shard_files = sorted(hashes_dir.glob('hashes_*.parquet'))

    if not shard_files:
        raise FileNotFoundError(f"No hash shard files found in {hashes_dir}")

    logger.info(f"Loading {len(shard_files)} shard files from {hashes_dir}")

    dfs = []
    for shard_file in shard_files:
        try:
            df = pd.read_parquet(shard_file)
            dfs.append(df)
        except Exception as e:
            logger.warning(f"Could not read {shard_file}: {e}")

    if not dfs:
        raise ValueError("No valid shard files could be loaded")

    combined_df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Loaded {len(combined_df)} total hash records")

    return combined_df


def filter_self_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove matches where an image is matched to itself.

    Args:
        df: DataFrame with image_id_1 and image_id_2 columns

    Returns:
        DataFrame with self-matches removed
    """
    return df[df['image_id_1'] != df['image_id_2']].copy()


def filter_same_user_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove matches where both images are from the same user.

    For coordination detection, we only care about different users
    sharing similar images.

    Args:
        df: DataFrame with user_id_1 and user_id_2 columns

    Returns:
        DataFrame with same-user matches removed
    """
    return df[df['user_id_1'] != df['user_id_2']].copy()


def compute_time_diff(ts1: str, ts2: str) -> Optional[float]:
    """
    Compute time difference in hours between two timestamps.

    Args:
        ts1: First timestamp string
        ts2: Second timestamp string

    Returns:
        Absolute time difference in hours, or None if parsing fails
    """
    dt1 = parse_timestamp(ts1)
    dt2 = parse_timestamp(ts2)

    if dt1 is None or dt2 is None:
        return None

    diff = abs((dt2 - dt1).total_seconds())
    return diff / 3600.0
