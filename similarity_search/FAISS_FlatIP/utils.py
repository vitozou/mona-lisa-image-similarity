"""
Utilities for FAISS FlatIP similarity search.

Provides shard loading, time window partitioning, day sharding, and edge deduplication.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


def add_date_key(metadata_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add date_key column (YYYY-MM-DD) from timestamp_utc.

    Args:
        metadata_df: DataFrame with 'timestamp_utc' column

    Returns:
        DataFrame with added 'date_key' column
    """
    df = metadata_df.copy()
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
    df['date_key'] = df['timestamp_utc'].dt.strftime('%Y-%m-%d')
    return df


def group_by_date(
    embeddings: np.ndarray,
    metadata: pd.DataFrame
) -> Dict[str, Tuple[np.ndarray, pd.DataFrame, np.ndarray]]:
    """
    Group embeddings and metadata by date_key.

    Args:
        embeddings: All embeddings, shape (N, embedding_dim)
        metadata: DataFrame with 'timestamp_utc' and 'image_id' columns

    Returns:
        Dict mapping date_key to (embeddings, metadata, image_ids) tuples
    """
    # Ensure date_key exists
    if 'date_key' not in metadata.columns:
        metadata = add_date_key(metadata)

    result = {}

    for date_key, group in metadata.groupby('date_key'):
        indices = group.index.tolist()
        group_embeddings = embeddings[indices]
        group_metadata = group.reset_index(drop=True)
        group_image_ids = group['image_id'].values

        result[date_key] = (group_embeddings, group_metadata, group_image_ids)
        logger.debug(f"Date {date_key}: {len(group_embeddings)} embeddings")

    logger.info(f"Grouped {len(embeddings)} embeddings into {len(result)} date shards")
    return result


def deduplicate_image_pairs(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate image pairs by ensuring (min_id, max_id) ordering.

    Pairs (A, B) and (B, A) are stored as a single edge.

    Args:
        pairs_df: DataFrame with 'image_id_1' and 'image_id_2' columns

    Returns:
        Deduplicated DataFrame with consistent ordering
    """
    if pairs_df.empty:
        return pairs_df

    df = pairs_df.copy()

    # Determine which rows need swapping
    swap_mask = df['image_id_1'] > df['image_id_2']

    # Swap image_id columns
    df.loc[swap_mask, ['image_id_1', 'image_id_2']] = (
        df.loc[swap_mask, ['image_id_2', 'image_id_1']].values
    )

    # Swap associated columns if they exist
    for suffix in ['user_id', 'timestamp']:
        col1, col2 = f'{suffix}_1', f'{suffix}_2'
        if col1 in df.columns and col2 in df.columns:
            df.loc[swap_mask, [col1, col2]] = (
                df.loc[swap_mask, [col2, col1]].values
            )

    # Remove duplicates, keeping highest similarity
    if 'similarity' in df.columns:
        df = df.sort_values('similarity', ascending=False)
        df = df.drop_duplicates(subset=['image_id_1', 'image_id_2'], keep='first')
    else:
        df = df.drop_duplicates(subset=['image_id_1', 'image_id_2'], keep='first')

    return df.reset_index(drop=True)


def get_shard_files(embeddings_dir: str) -> List[Tuple[Path, Path]]:
    """
    Get all shard file pairs (embeddings, metadata) from embeddings directory.
    
    Args:
        embeddings_dir: Directory containing sharded embeddings
        
    Returns:
        List of (embeddings_file, metadata_file) tuples
    """
    embeddings_path = Path(embeddings_dir)
    metadata_files = sorted(embeddings_path.glob("metadata_*.parquet"))
    
    shard_files = []
    for metadata_file in metadata_files:
        # Extract shard ID from filename
        try:
            shard_id = int(metadata_file.stem.split('_')[1])
        except (IndexError, ValueError):
            logger.warning(f"Could not parse shard ID from {metadata_file}")
            continue
        
        embeddings_file = embeddings_path / f"embeddings_{shard_id:04d}.npy"
        if embeddings_file.exists():
            shard_files.append((embeddings_file, metadata_file))
        else:
            logger.warning(f"Embeddings file not found for {metadata_file}")
    
    return shard_files


def load_shard(embedding_file: Path, metadata_file: Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Load a single shard (embeddings + metadata).
    
    Args:
        embedding_file: Path to .npy embeddings file
        metadata_file: Path to .parquet metadata file
        
    Returns:
        Tuple of (embeddings_array, metadata_dataframe)
    """
    embeddings = np.load(embedding_file).astype(np.float32)
    metadata = pd.read_parquet(metadata_file)
    
    # Ensure timestamps are datetime
    if 'timestamp_utc' in metadata.columns:
        metadata['timestamp_utc'] = pd.to_datetime(metadata['timestamp_utc'])
    
    return embeddings, metadata


def find_shards_in_time_range(
    embeddings_dir: str,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp
) -> List[Tuple[Path, Path]]:
    """
    Find shards that overlap time range using shard_manifest.parquet.
    
    Efficient: O(1) manifest load + O(n) in-memory filter (n = number of shards).
    
    Args:
        embeddings_dir: Directory containing embeddings and shard_manifest.parquet
        start_time: Start of time range
        end_time: End of time range
        
    Returns:
        List of (embeddings_file, metadata_file) tuples for overlapping shards
    """
    embeddings_path = Path(embeddings_dir)
    manifest_path = embeddings_path / "shard_manifest.parquet"
    
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"shard_manifest.parquet not found in {embeddings_dir}. "
            "Run Phase 2 embedding generation first."
        )
    
    manifest = pd.read_parquet(manifest_path)
    
    # Ensure timestamps are datetime
    manifest['min_timestamp'] = pd.to_datetime(manifest['min_timestamp'])
    manifest['max_timestamp'] = pd.to_datetime(manifest['max_timestamp'])
    
    # Filter: shard overlaps if (shard.min <= end_time) AND (shard.max >= start_time)
    overlapping = manifest[
        (manifest['min_timestamp'] <= end_time) &
        (manifest['max_timestamp'] >= start_time)
    ]
    
    # Return (embeddings_file, metadata_file) pairs
    return [
        (
            embeddings_path / row['embeddings_file'],
            embeddings_path / row['metadata_file']
        )
        for _, row in overlapping.iterrows()
    ]


def partition_into_windows(
    metadata_df: pd.DataFrame,
    window_days: float = 2.0,
    slide_days: float = 1.0
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Partition data into sliding time windows.
    
    Args:
        metadata_df: DataFrame with 'timestamp_utc' column
        window_days: Size of each window in days (default: 2.0)
        slide_days: Slide amount in days (default: 1.0, gives 50% overlap)
        
    Returns:
        List of (start_time, end_time) tuples for each window
    """
    if 'timestamp_utc' not in metadata_df.columns:
        raise ValueError("metadata_df must have 'timestamp_utc' column")
    
    timestamps = pd.to_datetime(metadata_df['timestamp_utc'])
    min_time = timestamps.min()
    max_time = timestamps.max()
    
    windows = []
    current_start = min_time
    
    while current_start < max_time:
        current_end = current_start + pd.Timedelta(days=window_days)
        windows.append((current_start, current_end))
        current_start = current_start + pd.Timedelta(days=slide_days)
    
    logger.info(f"Partitioned into {len(windows)} windows: {min_time} to {max_time}")
    return windows


def filter_by_time_window(
    metadata_df: pd.DataFrame,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp
) -> pd.DataFrame:
    """
    Filter metadata to time window.
    
    Args:
        metadata_df: DataFrame with 'timestamp_utc' column
        start_time: Start of time window (inclusive)
        end_time: End of time window (inclusive)
        
    Returns:
        Filtered DataFrame
    """
    if 'timestamp_utc' not in metadata_df.columns:
        raise ValueError("metadata_df must have 'timestamp_utc' column")
    
    timestamps = pd.to_datetime(metadata_df['timestamp_utc'])
    mask = (timestamps >= start_time) & (timestamps <= end_time)
    return metadata_df[mask].copy()


def deduplicate_edges(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate edges by ensuring (media_id_1, media_id_2) format (min, max).
    
    Ensures that (A, B) and (B, A) are stored as a single edge (min(A,B), max(A,B)).
    
    Args:
        pairs_df: DataFrame with 'media_id_1' and 'media_id_2' columns
        
    Returns:
        Deduplicated DataFrame with consistent (min, max) ordering
    """
    if 'media_id_1' not in pairs_df.columns or 'media_id_2' not in pairs_df.columns:
        raise ValueError("pairs_df must have 'media_id_1' and 'media_id_2' columns")
    
    # Create temporary columns for min/max
    pairs_df = pairs_df.copy()
    pairs_df['_min_id'] = pairs_df[['media_id_1', 'media_id_2']].min(axis=1)
    pairs_df['_max_id'] = pairs_df[['media_id_1', 'media_id_2']].max(axis=1)
    
    # Swap columns where needed to ensure (min, max) ordering
    swap_mask = pairs_df['media_id_1'] > pairs_df['media_id_2']
    
    # Swap media_id columns
    pairs_df.loc[swap_mask, 'media_id_1'], pairs_df.loc[swap_mask, 'media_id_2'] = (
        pairs_df.loc[swap_mask, 'media_id_2'],
        pairs_df.loc[swap_mask, 'media_id_1']
    )
    
    # Swap user_id, post_id, timestamp, image_path if they exist
    for col_suffix in ['user_id', 'post_id', 'timestamp', 'image_path']:
        col1 = f'{col_suffix}_1'
        col2 = f'{col_suffix}_2'
        if col1 in pairs_df.columns and col2 in pairs_df.columns:
            pairs_df.loc[swap_mask, col1], pairs_df.loc[swap_mask, col2] = (
                pairs_df.loc[swap_mask, col2],
                pairs_df.loc[swap_mask, col1]
            )
    
    # Remove temporary columns
    pairs_df = pairs_df.drop(columns=['_min_id', '_max_id'])
    
    # Remove duplicate edges (same media_id_1, media_id_2 pair)
    # Keep the one with highest similarity if similarity column exists
    if 'similarity' in pairs_df.columns:
        pairs_df = pairs_df.sort_values('similarity', ascending=False)
        pairs_df = pairs_df.drop_duplicates(
            subset=['media_id_1', 'media_id_2'],
            keep='first'
        )
    else:
        pairs_df = pairs_df.drop_duplicates(
            subset=['media_id_1', 'media_id_2'],
            keep='first'
        )
    
    return pairs_df.reset_index(drop=True)