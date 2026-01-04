"""
Utilities for FAISS HNSW day-sharded indexing.

Provides date key generation, grouping by day, and shard management.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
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


def get_window_date_keys(query_ts: datetime) -> List[str]:
    """
    Get date keys that cover the 48-hour window before query_ts.
    
    48 hours can span up to 3 calendar days.
    
    Args:
        query_ts: Query timestamp
        
    Returns:
        List of date keys (YYYY-MM-DD) covering the 48h window
    """
    return [
        query_ts.strftime("%Y-%m-%d"),
        (query_ts - timedelta(days=1)).strftime("%Y-%m-%d"),
        (query_ts - timedelta(days=2)).strftime("%Y-%m-%d"),
    ]


def load_all_day_indices(
    index_dir: str,
    indexer  # HNSWIndexer instance
) -> Dict[str, 'faiss.Index']:
    """
    Load all day-sharded FAISS indexes from a directory.
    
    Args:
        index_dir: Directory containing .faiss files named {date_key}.faiss
        indexer: HNSWIndexer instance for loading
        
    Returns:
        Dict mapping date_key to loaded FAISS index
    """
    import faiss
    
    index_path = Path(index_dir)
    indices = {}
    
    for faiss_file in index_path.glob("*.faiss"):
        date_key = faiss_file.stem  # e.g., "2024-01-15"
        try:
            indices[date_key] = indexer.load_index(str(faiss_file))
        except Exception as e:
            logger.warning(f"Failed to load index {faiss_file}: {e}")
    
    logger.info(f"Loaded {len(indices)} day-sharded indexes from {index_dir}")
    return indices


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
