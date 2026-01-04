"""
Shared utilities for image processing and data loading.
"""

import hashlib
import pandas as pd
from pathlib import Path
from typing import Optional
from PIL import Image
import logging

logger = logging.getLogger(__name__)


def load_image(image_path: str) -> Image.Image:
    """
    Load an image from a file path.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        PIL Image object in RGB mode
        
    Raises:
        FileNotFoundError: If the image file doesn't exist
        ValueError: If the image cannot be opened
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    try:
        img = Image.open(path)
        # Convert to RGB if necessary (handles RGBA, L, etc.)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return img
    except Exception as e:
        raise ValueError(f"Failed to load image {image_path}: {e}")


def hash_image_path(image_path: str) -> str:
    """
    Generate a hash (SHA256) of the image path to use as media_id.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Hexadecimal hash string (64 characters)
    """
    # Use SHA256 for a unique, deterministic identifier
    return hashlib.sha256(str(image_path).encode('utf-8')).hexdigest()


def validate_image(image_path: str) -> bool:
    """
    Validate that an image file exists and can be opened.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        True if the image is valid, False otherwise
    """
    try:
        path = Path(image_path)
        if not path.exists():
            logger.warning(f"Image path does not exist: {image_path}")
            return False
        
        # Try to open and verify it's a valid image
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception as e:
        logger.warning(f"Invalid image {image_path}: {e}")
        return False


def read_scraper_data(input_path: str) -> pd.DataFrame:
    """
    Read scraper output data from CSV or Parquet file.
    
    Expected columns:
    - user_id: str
    - post_id: str
    - timestamp_utc: str (ISO-8601)
    - image_url: str (optional)
    - image_path: str
    
    Args:
        input_path: Path to CSV or Parquet file
        
    Returns:
        DataFrame with scraper data
        
    Raises:
        FileNotFoundError: If the input file doesn't exist
        ValueError: If the file format is not supported or required columns are missing
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    # Determine file type and read accordingly
    suffix = path.suffix.lower()
    
    if suffix == '.parquet':
        df = pd.read_parquet(input_path)
    elif suffix == '.csv':
        df = pd.read_csv(input_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Expected .csv or .parquet")
    
    # Validate required columns
    required_columns = ['user_id', 'post_id', 'timestamp_utc', 'image_path']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    logger.info(f"Loaded {len(df)} records from {input_path}")
    return df

