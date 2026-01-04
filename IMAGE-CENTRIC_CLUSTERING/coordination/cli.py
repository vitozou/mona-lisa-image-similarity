"""
CLI for IMAGE-CENTRIC_CLUSTERING Pipeline - Layer 4: Coordination Detection

Detects coordinated users by finding pairs sharing multiple image clusters.

Usage:
    python -m IMAGE-CENTRIC_CLUSTERING.coordination.cli \
        --user-clusters output/user_mapping/user_clusters.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .detector import CoordinationDetector, load_user_clusters

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Detect coordinated users for IMAGE-CENTRIC_CLUSTERING pipeline.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage (min 2 shared clusters)
    python -m IMAGE-CENTRIC_CLUSTERING.coordination.cli \\
        --user-clusters output/user_mapping/user_clusters.json

    # Stricter threshold (min 3 shared clusters)
    python -m IMAGE-CENTRIC_CLUSTERING.coordination.cli \\
        --user-clusters output/user_mapping/user_clusters.json \\
        --min-shared-clusters 3
        """
    )

    parser.add_argument(
        '--user-clusters', '-i',
        type=str,
        required=True,
        help='Path to user_clusters.json from Layer 3'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/coordination',
        help='Output directory (default: output/coordination)'
    )

    parser.add_argument(
        '--min-shared-clusters', '-m',
        type=int,
        default=2,
        help='Minimum shared clusters to consider users coordinated (default: 2)'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input path
    input_path = Path(args.user_clusters)
    if not input_path.exists():
        logger.error(f"User clusters file not found: {args.user_clusters}")
        return 1

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load user clusters
    logger.info(f"Loading user clusters from {args.user_clusters}")
    try:
        user_clusters = load_user_clusters(str(input_path))
    except Exception as e:
        logger.error(f"Failed to load user clusters: {e}")
        return 1

    logger.info(f"Loaded clusters for {len(user_clusters)} users")

    # Initialize detector
    detector = CoordinationDetector(min_shared_clusters=args.min_shared_clusters)
    logger.info(f"Using: {detector}")

    # Find coordinated pairs
    logger.info("Finding coordinated pairs...")
    pairs_df = detector.find_coordinated_pairs(user_clusters)

    if len(pairs_df) == 0:
        logger.warning(
            f"No coordinated pairs found with min_shared_clusters={args.min_shared_clusters}. "
            "Consider lowering the threshold."
        )
        # Still save empty outputs
        pairs_df.to_parquet(output_dir / 'coordinated_pairs.parquet', index=False)
        with open(output_dir / 'coordinated_groups.json', 'w') as f:
            json.dump({'groups': [], 'stats': {}}, f, indent=2)
        return 0

    # Group coordinated users into communities
    logger.info("Grouping coordinated users into communities...")
    groups = detector.group_coordinated_users(pairs_df)

    # Compute statistics
    stats = detector.compute_stats(pairs_df, groups, user_clusters)

    # Print statistics
    logger.info("=" * 50)
    logger.info("Coordination Detection Results:")
    logger.info(f"  Total users analyzed: {stats['total_users']}")
    logger.info(f"  Coordinated pairs found: {stats['total_coordinated_pairs']}")
    logger.info(f"  Coordinated users: {stats['coordinated_users']} ({stats['coordination_rate']*100:.1f}%)")
    logger.info(f"  User groups (communities): {stats['total_groups']}")
    if stats['total_groups'] > 0:
        logger.info(f"  Largest group size: {stats['largest_group_size']}")
        logger.info(f"  Average group size: {stats['avg_group_size']:.2f}")
    logger.info(f"  Avg shared clusters per pair: {stats['avg_shared_clusters']:.2f}")
    logger.info(f"  Max shared clusters: {stats['max_shared_clusters']}")
    logger.info("=" * 50)

    # Save coordinated pairs
    pairs_path = output_dir / 'coordinated_pairs.parquet'
    pairs_df.to_parquet(pairs_path, index=False)
    logger.info(f"Saved coordinated pairs to {pairs_path}")

    # Also save as CSV
    csv_path = output_dir / 'coordinated_pairs.csv'
    # Convert list column to string for CSV
    pairs_csv = pairs_df.copy()
    pairs_csv['shared_clusters'] = pairs_csv['shared_clusters'].apply(
        lambda x: ','.join(map(str, x))
    )
    pairs_csv.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    # Save coordinated groups
    groups_output = {
        'groups': groups,
        'stats': stats
    }
    groups_path = output_dir / 'coordinated_groups.json'
    with open(groups_path, 'w') as f:
        json.dump(groups_output, f, indent=2)
    logger.info(f"Saved coordinated groups to {groups_path}")

    # Save statistics separately
    stats_path = output_dir / 'coordination_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved statistics to {stats_path}")

    logger.info("Layer 4 (Coordination Detection) complete!")
    logger.info(f"Output saved to {output_dir}")

    # Summary for research
    logger.info("")
    logger.info("=" * 50)
    logger.info("IMAGE-CENTRIC_CLUSTERING PIPELINE COMPLETE!")
    logger.info("=" * 50)
    logger.info(f"Detected {stats['total_coordinated_pairs']} coordinated user pairs")
    logger.info(f"Grouped into {stats['total_groups']} communities")

    return 0


if __name__ == '__main__':
    sys.exit(main())
