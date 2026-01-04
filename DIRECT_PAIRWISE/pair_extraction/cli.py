"""
CLI for DIRECT_PAIRWISE Pipeline - Layer 3: Pair Extraction

Extracts coordinated user pairs from image similarity pairs.
This is the final layer that outputs user-level coordination results.

Usage:
    python -m DIRECT_PAIRWISE.pair_extraction.cli \
        --image-pairs output/similarity_search/image_pairs.parquet
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .extractor import PairExtractor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Extract coordinated user pairs for DIRECT_PAIRWISE pipeline.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage (min 2 shared images)
    python -m DIRECT_PAIRWISE.pair_extraction.cli \\
        --image-pairs output/similarity_search/image_pairs.parquet

    # Stricter threshold (min 3 shared images)
    python -m DIRECT_PAIRWISE.pair_extraction.cli \\
        --image-pairs output/similarity_search/image_pairs.parquet \\
        --min-match-count 3

    # Save evidence for analysis
    python -m DIRECT_PAIRWISE.pair_extraction.cli \\
        --image-pairs output/similarity_search/image_pairs.parquet \\
        --save-evidence
        """
    )

    parser.add_argument(
        '--image-pairs', '-i',
        type=str,
        required=True,
        help='Path to image_pairs.parquet from Layer 2'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/pair_extraction',
        help='Output directory (default: output/pair_extraction)'
    )

    parser.add_argument(
        '--min-match-count', '-m',
        type=int,
        default=2,
        help='Minimum shared image pairs to consider users coordinated (default: 2)'
    )

    parser.add_argument(
        '--save-evidence',
        action='store_true',
        help='Save detailed evidence file (image pairs per user pair)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input path
    input_path = Path(args.image_pairs)
    if not input_path.exists():
        logger.error(f"Image pairs file not found: {args.image_pairs}")
        return 1

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("DIRECT_PAIRWISE Layer 3: Pair Extraction")
    logger.info("=" * 60)
    logger.info(f"Input: {args.image_pairs}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Min match count: {args.min_match_count}")

    # Load image pairs
    logger.info("Loading image pairs...")
    try:
        pairs_df = pd.read_parquet(input_path)
    except Exception as e:
        logger.error(f"Failed to load image pairs: {e}")
        return 1

    logger.info(f"Loaded {len(pairs_df)} image pairs")

    if len(pairs_df) == 0:
        logger.warning("No image pairs to process")
        # Save empty outputs
        empty_df = pd.DataFrame(columns=[
            'user_a', 'user_b', 'match_count',
            'avg_similarity', 'max_similarity', 'min_similarity'
        ])
        empty_df.to_parquet(output_dir / 'user_pairs.parquet', index=False)
        empty_df.to_csv(output_dir / 'user_pairs.csv', index=False)
        return 0

    # Initialize extractor
    extractor = PairExtractor(min_match_count=args.min_match_count)
    logger.info(f"Using: {extractor}")

    # Extract user pairs
    logger.info("Extracting user pairs...")
    user_pairs_df = extractor.extract_user_pairs(pairs_df)

    if len(user_pairs_df) == 0:
        logger.warning(
            f"No coordinated pairs found with min_match_count={args.min_match_count}. "
            "Consider lowering the threshold."
        )

    # Get statistics
    stats = extractor.get_stats()

    # Print statistics
    logger.info("=" * 60)
    logger.info("Pair Extraction Results:")
    logger.info(f"  Total image pairs processed: {stats['total_image_matches']}")
    logger.info(f"  User pairs before filter: {stats['total_user_pairs_before_filter']}")
    logger.info(f"  Coordinated pairs (>= {args.min_match_count} matches): {stats['coordinated_pairs']}")
    if 'overall_avg_similarity' in stats:
        logger.info(f"  Overall avg similarity: {stats['overall_avg_similarity']:.3f}")
    logger.info("=" * 60)

    # Save user pairs as parquet
    pairs_path = output_dir / 'user_pairs.parquet'
    user_pairs_df.to_parquet(pairs_path, index=False)
    logger.info(f"Saved user pairs to {pairs_path}")

    # Save user pairs as CSV
    csv_path = output_dir / 'user_pairs.csv'
    user_pairs_df.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    # Save statistics
    stats_path = output_dir / 'extraction_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved statistics to {stats_path}")

    # Save evidence if requested
    if args.save_evidence:
        evidence = extractor.get_evidence()
        evidence_path = output_dir / 'user_pairs_evidence.json'
        with open(evidence_path, 'w') as f:
            json.dump(evidence, f, indent=2)
        logger.info(f"Saved evidence to {evidence_path}")

    logger.info("=" * 60)
    logger.info("DIRECT_PAIRWISE PIPELINE COMPLETE!")
    logger.info("=" * 60)
    logger.info(f"Detected {len(user_pairs_df)} coordinated user pairs")
    if len(user_pairs_df) > 0:
        logger.info(f"Top pair: {user_pairs_df.iloc[0]['user_a']} <-> {user_pairs_df.iloc[0]['user_b']}")
        logger.info(f"  Shared images: {user_pairs_df.iloc[0]['match_count']}")
        logger.info(f"  Avg similarity: {user_pairs_df.iloc[0]['avg_similarity']:.3f}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
