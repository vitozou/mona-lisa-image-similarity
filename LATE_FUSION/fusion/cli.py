"""
Late Fusion CLI

Command-line interface for combining image and text similarity pairs.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from .score_combiner import LateFusionCombiner

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_pairs(path: Path) -> Optional[pd.DataFrame]:
    """Load pairs DataFrame from parquet or CSV."""
    if not path.exists():
        logger.warning(f"Pairs file not found: {path}")
        return None

    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    elif path.suffix == '.csv':
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def run_fusion(
    image_pairs_path: Optional[Path],
    text_pairs_path: Optional[Path],
    output_dir: Path,
    fusion_method: str = 'weighted_avg',
    alpha: float = 0.5,
    image_threshold: float = 0.85,
    text_threshold: float = 0.80,
    join_on: str = 'post_id'
) -> None:
    """
    Run late fusion on image and text similarity pairs.

    Args:
        image_pairs_path: Path to image pairs parquet/csv
        text_pairs_path: Path to text pairs parquet/csv
        output_dir: Output directory for fused pairs
        fusion_method: Fusion method (weighted_avg, max, geometric, harmonic)
        alpha: Weight for image similarity (for weighted_avg)
        image_threshold: Minimum image similarity
        text_threshold: Minimum text similarity
        join_on: Join key type ('post_id' or 'user_id')
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load pairs
    logger.info("Loading similarity pairs...")

    image_pairs = None
    if image_pairs_path:
        image_pairs = load_pairs(image_pairs_path)
        if image_pairs is not None:
            logger.info(f"Loaded {len(image_pairs)} image pairs")

    text_pairs = None
    if text_pairs_path:
        text_pairs = load_pairs(text_pairs_path)
        if text_pairs is not None:
            logger.info(f"Loaded {len(text_pairs)} text pairs")

    if image_pairs is None and text_pairs is None:
        logger.error("No pairs to fuse. Exiting.")
        return

    # Initialize combiner
    combiner = LateFusionCombiner(
        fusion_method=fusion_method,
        alpha=alpha,
        image_threshold=image_threshold,
        text_threshold=text_threshold
    )

    # Combine pairs
    logger.info("=" * 60)
    logger.info("Combining similarity pairs...")
    logger.info("=" * 60)

    fused_pairs = combiner.combine_pair_dataframes(
        image_pairs,
        text_pairs,
        join_on=join_on
    )

    if len(fused_pairs) == 0:
        logger.warning("No fused pairs generated")
        return

    # Get and log statistics
    stats = combiner.get_statistics(fused_pairs)
    logger.info(f"Fusion statistics: {stats}")

    # Save fused pairs
    output_path = output_dir / 'fused_pairs.parquet'
    fused_pairs.to_parquet(output_path, index=False)
    logger.info(f"Saved {len(fused_pairs)} fused pairs to {output_path}")

    # Also save as CSV for easy inspection
    csv_path = output_dir / 'fused_pairs.csv'
    fused_pairs.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    # Save statistics
    stats_df = pd.DataFrame([{
        'fusion_method': fusion_method,
        'alpha': alpha,
        'image_threshold': image_threshold,
        'text_threshold': text_threshold,
        'total_pairs': stats['total_pairs'],
        'both_modalities': stats['fusion_type_counts'].get('both', 0),
        'image_only': stats['fusion_type_counts'].get('image_only', 0),
        'text_only': stats['fusion_type_counts'].get('text_only', 0),
        'mean_fused_similarity': stats['fused_similarity']['mean']
    }])
    stats_df.to_parquet(output_dir / 'fusion_stats.parquet', index=False)

    logger.info("=" * 60)
    logger.info("Late fusion complete!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Late Fusion: Combine image and text similarity pairs'
    )

    parser.add_argument(
        '--image-pairs', '-i',
        type=str,
        default=None,
        help='Path to image similarity pairs (parquet or csv)'
    )

    parser.add_argument(
        '--text-pairs', '-t',
        type=str,
        default=None,
        help='Path to text similarity pairs (parquet or csv)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output/LATE_FUSION/fused',
        help='Output directory'
    )

    parser.add_argument(
        '--fusion-method', '-m',
        type=str,
        choices=['weighted_avg', 'max', 'geometric', 'harmonic'],
        default='weighted_avg',
        help='Fusion method (default: weighted_avg)'
    )

    parser.add_argument(
        '--alpha', '-a',
        type=float,
        default=0.5,
        help='Weight for image similarity in weighted_avg (default: 0.5)'
    )

    parser.add_argument(
        '--image-threshold',
        type=float,
        default=0.85,
        help='Minimum image similarity threshold (default: 0.85)'
    )

    parser.add_argument(
        '--text-threshold',
        type=float,
        default=0.80,
        help='Minimum text similarity threshold (default: 0.80)'
    )

    parser.add_argument(
        '--join-on',
        type=str,
        choices=['post_id', 'user_id'],
        default='post_id',
        help='Join key for merging pairs (default: post_id)'
    )

    args = parser.parse_args()

    # Validate inputs
    if args.image_pairs is None and args.text_pairs is None:
        parser.error("At least one of --image-pairs or --text-pairs is required")

    # Run fusion
    run_fusion(
        image_pairs_path=Path(args.image_pairs) if args.image_pairs else None,
        text_pairs_path=Path(args.text_pairs) if args.text_pairs else None,
        output_dir=Path(args.output),
        fusion_method=args.fusion_method,
        alpha=args.alpha,
        image_threshold=args.image_threshold,
        text_threshold=args.text_threshold,
        join_on=args.join_on
    )


if __name__ == '__main__':
    main()
