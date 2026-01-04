"""
Utility functions for EXACT_HASH hashing module.

Provides helpers for reading data, validating images, and generating IDs.
"""

import hashlib
from pathlib import Path
from typing import Union

import pandas as pd


def read_scraper_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Read scraper output data (CSV or Parquet).

    Args:
        file_path: Path to the data file

    Returns:
        DataFrame with columns: image_path, user_id, post_id, timestamp_utc

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is not supported
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix == '.parquet':
        df = pd.read_parquet(path)
    elif path.suffix == '.csv':
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    # Ensure required columns exist
    required_cols = ['image_path', 'user_id', 'post_id', 'timestamp_utc']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def validate_image(image_path: Union[str, Path]) -> bool:
    """
    Check if an image file exists and is readable.

    Args:
        image_path: Path to the image file

    Returns:
        True if file exists and is readable, False otherwise
    """
    try:
        path = Path(image_path)
        return path.exists() and path.is_file()
    except Exception:
        return False


def hash_image_path(image_path: str) -> str:
    """
    Generate a unique media_id from the image path.

    Uses MD5 hash of the path string for consistency.

    Args:
        image_path: Path to the image file

    Returns:
        Hex string media_id (32 characters)
    """
    return hashlib.md5(str(image_path).encode()).hexdigest()


__all__ = [
    'read_scraper_data',
    'validate_image',
    'hash_image_path',
]
