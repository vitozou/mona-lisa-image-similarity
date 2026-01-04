"""
CLI for EXACT_HASH Pipeline - Layer 2: Exact Matching

Finds byte-identical images by grouping on cryptographic hash.
Every match has similarity = 1.0 (perfect match, zero false positives).

Usage:
    python -m EXACT_HASH.matching.cli --hashes-dir output/hashes/md5
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .matcher import ExactMatcher

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Find byte-identical images for EXACT_HASH pipeline.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage (48h time window, min 2 copies)
    python -m EXACT_HASH.matching.cli \\
        --hashes-dir output/hashes/md5

    # No time window (match all)
    python -m EXACT_HASH.matching.cli \\
        --hashes-dir output/hashes/md5 \\
        --time-window 0

    # Stricter threshold (min 3 copies)
    python -m EXACT_HASH.matching.cli \\
        --hashes-dir output/hashes/md5 \\
        --min-copies 3
        """
    )

    parser.add_argument(
        '--hashes-dir', '-i',
        type=str,
        required=True,
        help='Directory containing hashes from Layer 1'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/matching',
        help='Output directory (default: output/matching)'
    )

    parser.add_argument(
        '--time-window', '-t',
        type=float,
        default=48,
        help='Time window in hours (default: 48, 0 to disable)'
    )

    parser.add_argument(
        '--min-copies', '-m',
        type=int,
        default=2,
        help='Minimum copies of an image to consider (default: 2)'
    )

    parser.add_argument(
        '--min-match-count',
        type=int,
        default=2,
        help='Minimum shared images for user pair (default: 2)'
    )

    parser.add_argument(
        '--save-groups',
        action='store_true',
        help='Save duplicate groups file'
    )

    parser.add_argument(
        '--save-image-pairs',
        action='store_true',
        help='Save image-level pairs file'
    )

    return parser.parse_args()


def load_hashes(hashes_dir: Path) -> pd.DataFrame:
    """Load all hash shards from directory."""
    all_dfs = []

    # Load from shard files
    for parquet_file in sorted(hashes_dir.glob('hashes_*.parquet')):
        df = pd.read_parquet(parquet_file)
        all_dfs.append(df)

    if not all_dfs:
        raise FileNotFoundError(f"No hash files found in {hashes_dir}")

    combined = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Loaded {len(combined)} hashes from {len(all_dfs)} shards")

    return combined


def main():
    args = parse_args()

    # Validate input
    hashes_dir = Path(args.hashes_dir)
    if not hashes_dir.exists():
        logger.error(f"Hashes directory not found: {hashes_dir}")
        return 1

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse time window
    time_window = args.time_window if args.time_window > 0 else None

    logger.info("=" * 60)
    logger.info("EXACT_HASH Layer 2: Exact Matching")
    logger.info("=" * 60)
    logger.info(f"Input: {hashes_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Time window: {time_window}h" if time_window else "Time window: disabled")
    logger.info(f"Min copies: {args.min_copies}")
    logger.info(f"Min match count for user pairs: {args.min_match_count}")

    # Load hashes
    logger.info("Loading hashes...")
    try:
        hashes_df = load_hashes(hashes_dir)
    except Exception as e:
        logger.error(f"Failed to load hashes: {e}")
        return 1

    # Initialize matcher
    matcher = ExactMatcher(
        time_window_hours=time_window,
        min_copies=args.min_copies
    )
    logger.info(f"Using: {matcher}")

    # Find duplicate groups
    logger.info("Finding duplicate image groups...")
    groups_df = matcher.find_duplicates(hashes_df)

    if len(groups_df) == 0:
        logger.warning(
            f"No duplicate groups found with min_copies={args.min_copies}. "
            "Consider lowering the threshold."
        )
        # Save empty outputs
        pd.DataFrame(columns=['user_a', 'user_b', 'match_count', 'avg_similarity']).to_parquet(
            output_dir / 'user_pairs.parquet', index=False
        )
        return 0

    # Get stats
    stats = matcher.get_stats(groups_df)

    # Save duplicate groups if requested
    if args.save_groups:
        groups_path = output_dir / 'duplicate_groups.parquet'
        groups_df.to_parquet(groups_path, index=False)
        logger.info(f"Saved duplicate groups to {groups_path}")

    # Generate pairwise matches
    logger.info("Generating pairwise matches...")
    matches_df = matcher.to_pairwise_matches(groups_df)

    if len(matches_df) == 0:
        logger.warning("No pairwise matches found (all duplicates from same user or outside time window)")
        pd.DataFrame(columns=['user_a', 'user_b', 'match_count', 'avg_similarity']).to_parquet(
            output_dir / 'user_pairs.parquet', index=False
        )
        return 0

    # Save image pairs if requested
    if args.save_image_pairs:
        pairs_path = output_dir / 'image_pairs.parquet'
        matches_df.to_parquet(pairs_path, index=False)
        logger.info(f"Saved image pairs to {pairs_path}")

        # Also CSV for inspection
        matches_df.to_csv(output_dir / 'image_pairs.csv', index=False)

    # Aggregate to user pairs
    logger.info("Aggregating to user pairs...")
    user_pairs_df = matcher.aggregate_to_user_pairs(
        matches_df,
        min_match_count=args.min_match_count
    )

    # Save user pairs
    user_pairs_path = output_dir / 'user_pairs.parquet'
    user_pairs_df.to_parquet(user_pairs_path, index=False)
    logger.info(f"Saved user pairs to {user_pairs_path}")

    # Also save as CSV
    csv_path = output_dir / 'user_pairs.csv'
    user_pairs_df.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    # Save statistics
    stats['image_pairs_count'] = len(matches_df)
    stats['user_pairs_count'] = len(user_pairs_df)
    stats_path = output_dir / 'matching_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved statistics to {stats_path}")

    # Print summary
    logger.info("=" * 60)
    logger.info("EXACT_HASH PIPELINE COMPLETE!")
    logger.info("=" * 60)
    logger.info(f"Duplicate image groups: {stats['duplicate_image_groups']}")
    logger.info(f"Total duplicate copies: {stats['total_duplicate_copies']}")
    logger.info(f"Users with duplicates: {stats['users_with_duplicates']}")
    logger.info(f"Image pairs: {len(matches_df)}")
    logger.info(f"Coordinated user pairs: {len(user_pairs_df)}")
    if len(user_pairs_df) > 0:
        logger.info(f"Top pair: {user_pairs_df.iloc[0]['user_a']} <-> {user_pairs_df.iloc[0]['user_b']}")
        logger.info(f"  Shared identical images: {user_pairs_df.iloc[0]['match_count']}")
    logger.info("=" * 60)

    return 0


if __name__ == '__main__':
    sys.exit(main())
