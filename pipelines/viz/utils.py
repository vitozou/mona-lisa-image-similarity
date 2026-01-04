"""
Shared visualization utilities.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def ensure_output_dir(path: Path) -> Path:
    """Ensure output directory exists."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def truncate_label(label: str, max_length: int = 15) -> str:
    """Truncate label for display."""
    if len(label) <= max_length:
        return label
    return label[:max_length - 3] + '...'


def get_node_sizes(
    degrees: dict,
    min_size: int = 100,
    max_size: int = 1000
) -> List[int]:
    """Calculate node sizes based on degree."""
    if not degrees:
        return []

    values = list(degrees.values())
    min_deg = min(values)
    max_deg = max(values)

    if max_deg == min_deg:
        return [min_size + (max_size - min_size) // 2] * len(values)

    sizes = []
    for node in degrees:
        normalized = (degrees[node] - min_deg) / (max_deg - min_deg)
        size = int(min_size + normalized * (max_size - min_size))
        sizes.append(size)

    return sizes


def get_edge_widths(
    weights: List[float],
    min_width: float = 0.5,
    max_width: float = 5.0
) -> List[float]:
    """Calculate edge widths based on weight."""
    if not weights:
        return []

    min_w = min(weights)
    max_w = max(weights)

    if max_w == min_w:
        return [(min_width + max_width) / 2] * len(weights)

    widths = []
    for w in weights:
        normalized = (w - min_w) / (max_w - min_w)
        width = min_width + normalized * (max_width - min_width)
        widths.append(width)

    return widths


def subsample_data(
    data: np.ndarray,
    max_samples: int,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Subsample data if too large.

    Returns:
        Tuple of (subsampled_data, indices)
    """
    n_samples = len(data)
    if n_samples <= max_samples:
        return data, np.arange(n_samples)

    np.random.seed(random_state)
    indices = np.random.choice(n_samples, max_samples, replace=False)
    indices.sort()

    return data[indices], indices


def format_similarity(value: float) -> str:
    """Format similarity value for display."""
    return f"{value:.3f}"


def format_count(value: int) -> str:
    """Format count with thousands separator."""
    return f"{value:,}"


def save_figure_multi_format(
    fig,
    output_path: Path,
    formats: List[str],
    dpi: int = 150
) -> List[Path]:
    """
    Save matplotlib figure in multiple formats.

    Args:
        fig: matplotlib figure
        output_path: Base output path (without extension)
        formats: List of formats ('png', 'pdf', 'svg')
        dpi: DPI for raster formats

    Returns:
        List of saved file paths
    """
    import matplotlib.pyplot as plt

    saved_paths = []
    for fmt in formats:
        if fmt == 'html':
            continue  # Skip HTML for matplotlib

        path = output_path.with_suffix(f'.{fmt}')
        fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
        saved_paths.append(path)
        logger.debug(f"Saved {path}")

    plt.close(fig)
    return saved_paths
