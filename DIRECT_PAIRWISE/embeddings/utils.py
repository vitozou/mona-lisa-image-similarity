"""
Utility functions for DIRECT_PAIRWISE embeddings.

Imports and re-exports components from CO-IMAGE using importlib
(required because CO-IMAGE has a hyphen in the name).
"""

import sys
import importlib.util
from pathlib import Path

# Project root (parent of DIRECT_PAIRWISE)
_project_root = Path(__file__).parent.parent.parent
_coimage_path = _project_root / "CO-IMAGE"


def _load_module(module_name: str, file_path: Path):
    """Load a Python module from file path."""
    if not file_path.exists():
        raise FileNotFoundError(f"Module not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Load CO-IMAGE utility modules
_utils_path = _coimage_path / "embeddings" / "image" / "utils.py"
_coimage_utils = _load_module("coimage_utils", _utils_path)

# Re-export utility functions from CO-IMAGE
hash_image_path = _coimage_utils.hash_image_path
validate_image = _coimage_utils.validate_image
load_image = _coimage_utils.load_image
read_scraper_data = _coimage_utils.read_scraper_data


# Load CLIP encoder
_clip_encoder_path = _coimage_path / "embeddings" / "image" / "CLIP" / "encoder.py"
_clip_module = _load_module("clip_encoder", _clip_encoder_path)
CLIPImageEncoder = _clip_module.CLIPImageEncoder


# Load DINOv2 encoder
_dinov2_encoder_path = _coimage_path / "embeddings" / "image" / "DINOv2" / "encoder.py"
_dinov2_module = _load_module("dinov2_encoder", _dinov2_encoder_path)
DINOv2ImageEncoder = _dinov2_module.DINOv2ImageEncoder


# Load ShardManager
_shard_manager_path = _coimage_path / "embeddings" / "image" / "CLIP" / "shard_manager.py"
_shard_module = _load_module("shard_manager", _shard_manager_path)
ShardManager = _shard_module.ShardManager


# Encoder name to class mapping
ENCODERS = {
    'clip': CLIPImageEncoder,
    'dinov2': DINOv2ImageEncoder,
}


def get_encoder(
    encoder_type: str,
    device: str = None,
    batch_size: int = 32,
    num_gpus: int = 1,
    num_workers: int = 0
):
    """
    Factory function to get an encoder by name.

    Args:
        encoder_type: One of 'clip', 'dinov2'
        device: Device to use ('cuda', 'cpu', 'mps', or None for auto)
        batch_size: Default batch size for encoding (default: 32)
        num_gpus: Number of GPUs for DataParallel (default: 1, single GPU)
        num_workers: DataLoader workers for parallel I/O (default: 0, sequential)

    Returns:
        Encoder instance

    Raises:
        ValueError: If encoder_type is not recognized
    """
    if encoder_type not in ENCODERS:
        raise ValueError(
            f"Unknown encoder: {encoder_type}. "
            f"Available: {list(ENCODERS.keys())}"
        )

    encoder_class = ENCODERS[encoder_type]

    kwargs = {
        'batch_size': batch_size,
        'num_gpus': num_gpus,
        'num_workers': num_workers
    }
    if device:
        kwargs['device'] = device

    return encoder_class(**kwargs)


__all__ = [
    # Utilities
    'hash_image_path',
    'validate_image',
    'load_image',
    'read_scraper_data',
    # Encoders
    'CLIPImageEncoder',
    'DINOv2ImageEncoder',
    'ENCODERS',
    'get_encoder',
    # Shard Management
    'ShardManager',
]
