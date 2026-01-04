"""
CLI for PERCEPTUAL_HASH Pipeline - Layer 2: Hamming Distance Matching

Finds similar image pairs by comparing perceptual hashes using Hamming distance,
then builds user-user coordination graph.

Usage:
    python -m PERCEPTUAL_HASH.matching.cli --hashes-dir output/hashes/
"""

import argparse
import logging
import sys
import importlib.util
from pathlib import Path

import pandas as pd

from .matcher import HammingMatcher
from .utils import load_hashes

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_user_graph_builder():
    """
    Load UserGraphBuilder from CO-IMAGE using importlib.

    CO-IMAGE has a hyphen which Python can't import directly.
    """
    project_root = Path(__file__).parent.parent.parent
    graph_builder_path = (
        project_root / "CO-IMAGE" / "similarity_search" / "common" / "graph_builder.py"
    )

    if not graph_builder_path.exists():
        raise FileNotFoundError(
            f"UserGraphBuilder not found at {graph_builder_path}. "
            "Ensure CO-IMAGE pipeline is present."
        )

    spec = importlib.util.spec_from_file_location("graph_builder", graph_builder_path)
    graph_builder_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graph_builder_module)

    return graph_builder_module.UserGraphBuilder


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Find similar images using Hamming distance on perceptual hashes.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Find matches with default settings
    python -m PERCEPTUAL_HASH.matching.cli --hashes-dir output/hashes/

    # Use stricter matching (fewer false positives)
    python -m PERCEPTUAL_HASH.matching.cli --hashes-dir output/hashes/ --max-distance 5

    # Wider time window
    python -m PERCEPTUAL_HASH.matching.cli --hashes-dir output/hashes/ --window-hours 72
        """
    )

    parser.add_argument(
        '--hashes-dir', '-i',
        type=str,
        required=True,
        help='Path to Layer 1 output directory containing hashes_*.parquet files'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/matches',
        help='Output directory for match results (default: output/matches)'
    )

    parser.add_argument(
        '--max-distance', '-d',
        type=int,
        default=10,
        help='Maximum Hamming distance to consider a match (default: 10). '
             'Lower = stricter matching.'
    )

    parser.add_argument(
        '--hash-bits',
        type=int,
        choices=[64, 256],
        default=64,
        help='Number of bits in hash: 64 (hash_size=8) or 256 (hash_size=16) (default: 64)'
    )

    parser.add_argument(
        '--window-hours', '-w',
        type=int,
        default=48,
        help='Time window in hours for matches (default: 48)'
    )

    parser.add_argument(
        '--min-match-count', '-m',
        type=int,
        default=2,
        help='Minimum image matches required for user edge (default: 2)'
    )

    parser.add_argument(
        '--save-image-matches',
        action='store_true',
        help='Save image-level matches to matches.parquet (for debugging/analysis)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input directory
    hashes_dir = Path(args.hashes_dir)
    if not hashes_dir.exists():
        logger.error(f"Hashes directory not found: {args.hashes_dir}")
        return 1

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load UserGraphBuilder from CO-IMAGE
    try:
        UserGraphBuilder = load_user_graph_builder()
        logger.info("Loaded UserGraphBuilder from CO-IMAGE")
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1

    # Load hashes
    logger.info(f"Loading hashes from {args.hashes_dir}")
    try:
        hashes_df = load_hashes(hashes_dir)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Failed to load hashes: {e}")
        return 1

    # Detect hash_bits from data if available
    hash_bits = args.hash_bits
    if 'hash_bits' in hashes_df.columns:
        detected_bits = hashes_df['hash_bits'].iloc[0]
        if detected_bits != hash_bits:
            logger.info(f"Detected hash_bits={detected_bits} from data, using that instead of {hash_bits}")
            hash_bits = detected_bits

    # Initialize matcher
    matcher = HammingMatcher(
        max_distance=args.max_distance,
        hash_bits=hash_bits
    )

    # Find similar pairs
    logger.info(f"Finding similar pairs (max_distance={args.max_distance}, window_hours={args.window_hours})")
    matches_df = matcher.find_similar_pairs(
        hashes_df=hashes_df,
        window_hours=args.window_hours,
        show_progress=True
    )

    logger.info(f"Found {len(matches_df)} image pairs")

    if len(matches_df) == 0:
        logger.warning("No matches found. Consider increasing --max-distance or --window-hours")
        return 0

    # Save image-level matches if requested
    if args.save_image_matches:
        matches_path = output_dir / 'matches.parquet'
        matches_df.to_parquet(matches_path, index=False)
        logger.info(f"Saved image matches to {matches_path}")

    # Build user graph
    logger.info(f"Building user graph (min_match_count={args.min_match_count})")
    graph_builder = UserGraphBuilder(min_match_count=args.min_match_count)
    graph_builder.add_image_pairs(matches_df)

    # Get and save user edges
    user_edges = graph_builder.get_user_edges()
    logger.info(f"Built {len(user_edges)} user edges")

    if len(user_edges) == 0:
        logger.warning(
            "No user edges created. Consider lowering --min-match-count or "
            "increasing --max-distance"
        )
        return 0

    # Save user edges in both formats
    parquet_path = output_dir / 'user_edges.parquet'
    csv_path = output_dir / 'user_edges.csv'

    user_edges.to_parquet(parquet_path, index=False)
    user_edges.to_csv(csv_path, index=False)

    logger.info(f"Saved user edges to {parquet_path} and {csv_path}")

    # Print summary statistics
    stats = graph_builder.get_stats()
    logger.info("=" * 50)
    logger.info("Summary Statistics:")
    logger.info(f"  Total image matches: {stats['total_image_matches']}")
    logger.info(f"  Total user pairs: {stats['total_user_pairs']}")
    logger.info(f"  Strong user pairs (>={args.min_match_count} matches): {stats['strong_pairs']}")
    logger.info(f"  Average matches per user pair: {stats['total_image_matches'] / max(stats['total_user_pairs'], 1):.2f}")

    if len(user_edges) > 0:
        logger.info(f"  Highest edge weight: {user_edges['weight'].max():.4f}")
        logger.info(f"  Average edge weight: {user_edges['weight'].mean():.4f}")
        logger.info(f"  Max match count: {user_edges['match_count'].max()}")

    logger.info("=" * 50)
    logger.info("Layer 2 (Matching) complete!")
    logger.info(f"Output saved to {output_dir}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
