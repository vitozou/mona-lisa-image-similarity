"""
Utilities for graph construction.

Provides canonicalization, feature computation, and timing statistics.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
import logging

logger = logging.getLogger(__name__)


def canonicalize_user_pair(user_id_1: str, user_id_2: str) -> Tuple[str, str]:
    """
    Canonicalize user pair to undirected edge format (min, max).
    
    Args:
        user_id_1: First user identifier
        user_id_2: Second user identifier
        
    Returns:
        Tuple of (min(user_id_1, user_id_2), max(user_id_1, user_id_2))
    """
    if user_id_1 <= user_id_2:
        return (user_id_1, user_id_2)
    else:
        return (user_id_2, user_id_1)


def compute_topm_mean(similarities: List[float], m: int) -> float:
    """
    Compute mean of top m similarities.
    
    Args:
        similarities: List of similarity scores
        m: Number of top similarities to average
        
    Returns:
        Mean of top m similarities, or 0.0 if list is empty
    """
    if not similarities:
        return 0.0
    
    if len(similarities) <= m:
        return float(np.mean(similarities))
    
    # Sort descending and take top m
    sorted_sims = sorted(similarities, reverse=True)
    return float(np.mean(sorted_sims[:m]))


def compute_timing_stats(
    timestamps_1: pd.Series,
    timestamps_2: pd.Series
) -> Dict[str, float]:
    """
    Compute timing statistics for matched pairs.
    
    Args:
        timestamps_1: Series of timestamps for first media
        timestamps_2: Series of timestamps for second media
        
    Returns:
        Dictionary with timing statistics:
        - min_dt_hours: Minimum time difference in hours
        - median_dt_hours: Median time difference in hours
        - first_ts: Earliest timestamp (min of all timestamps)
        - last_ts: Latest timestamp (max of all timestamps)
        - active_span_hours: Time span from first to last in hours
    """
    # Ensure timestamps are datetime
    ts1 = pd.to_datetime(timestamps_1)
    ts2 = pd.to_datetime(timestamps_2)
    
    # Compute time differences
    dt_hours = (ts1 - ts2).abs().dt.total_seconds() / 3600.0
    
    # Get all timestamps
    all_timestamps = pd.concat([ts1, ts2])
    
    # Compute statistics
    stats = {
        'min_dt_hours': float(dt_hours.min()) if len(dt_hours) > 0 else 0.0,
        'median_dt_hours': float(dt_hours.median()) if len(dt_hours) > 0 else 0.0,
        'first_ts': str(all_timestamps.min()) if len(all_timestamps) > 0 else None,
        'last_ts': str(all_timestamps.max()) if len(all_timestamps) > 0 else None,
    }
    
    # Compute active span
    if len(all_timestamps) > 0:
        span = (all_timestamps.max() - all_timestamps.min()).total_seconds() / 3600.0
        stats['active_span_hours'] = float(span)
    else:
        stats['active_span_hours'] = 0.0
    
    return stats



