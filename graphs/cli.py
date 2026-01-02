"""
CLI script for building user similarity graph from similarity pairs.

Converts media-level matches into weighted user-user edges.
"""

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from graphs.builder import GraphBuilder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Build user similarity graph from similarity pairs"
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to similarity_pairs.parquet from Phase 3'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output/graphs/user_edges.parquet',
        help='Output path for user edges (default: output/graphs/user_edges.parquet)'
    )
    
    parser.add_argument(
        '--min-match-count',
        type=int,
        default=2,
        help='Minimum number of matches required (default: 2)'
    )
    
    parser.add_argument(
        '--min-unique-posts',
        type=int,
        default=2,
        help='Minimum unique posts per user (default: 2)'
    )
    
    parser.add_argument(
        '--min-topm-mean',
        type=float,
        default=0.85,
        help='Minimum topm_mean threshold (default: 0.85)'
    )
    
    parser.add_argument(
        '--topm',
        type=int,
        default=3,
        help='Number of top similarities to average (default: 3)'
    )
    
    parser.add_argument(
        '--weight-method',
        type=str,
        choices=['count', 'similarity', 'combined'],
        default='combined',
        help='Edge weight method: count, similarity, or combined (default: combined)'
    )
    
    parser.add_argument(
        '--drop-self-edges',
        action='store_true',
        help='Drop edges where user_id_1 == user_id_2'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Reading similarity pairs from: {args.input}")
    try:
        pairs_df = pd.read_parquet(input_path)
    except Exception as e:
        logger.error(f"Failed to read input file: {e}")
        sys.exit(1)
    
    logger.info(f"Loaded {len(pairs_df)} similarity pairs")
    
    # Validate required columns
    required_columns = ['user_id_1', 'user_id_2', 'similarity']
    missing_columns = [col for col in required_columns if col not in pairs_df.columns]
    
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        sys.exit(1)
    
    # Initialize graph builder
    builder = GraphBuilder(
        min_match_count=args.min_match_count,
        min_unique_posts=args.min_unique_posts,
        min_topm_mean=args.min_topm_mean,
        topm=args.topm,
        weight_method=args.weight_method,
        drop_self_edges=args.drop_self_edges
    )
    
    logger.info("Building user similarity graph...")
    logger.info(f"Conservative rules: match_count>={args.min_match_count}, "
                f"unique_posts>={args.min_unique_posts}, topm_mean>={args.min_topm_mean}")
    logger.info(f"Weight method: {args.weight_method}, topm: {args.topm}")
    
    # Build graph
    try:
        edges_df = builder.build_graph(pairs_df)
    except Exception as e:
        logger.error(f"Error building graph: {e}", exc_info=True)
        sys.exit(1)
    
    if len(edges_df) == 0:
        logger.warning("No edges generated. Check conservative rules or input data.")
        sys.exit(0)
    
    # Write output
    logger.info(f"Writing {len(edges_df)} edges to: {args.output}")
    try:
        edges_df.to_parquet(output_path, index=False)
        logger.info(f"Successfully wrote user edges to: {output_path}")
    except Exception as e:
        logger.error(f"Failed to write output: {e}")
        sys.exit(1)
    
    # Print statistics
    logger.info("\nGraph Statistics:")
    logger.info(f"  Total edges: {len(edges_df)}")
    logger.info(f"  Total nodes: {len(set(edges_df['user_u'].tolist() + edges_df['user_v'].tolist()))}")
    logger.info(f"  Mean match_count: {edges_df['match_count'].mean():.2f}")
    logger.info(f"  Mean topm_mean: {edges_df['topm_mean'].mean():.3f}")
    logger.info(f"  Mean weight: {edges_df['weight'].mean():.3f}")
    logger.info(f"  Weight range: [{edges_df['weight'].min():.3f}, {edges_df['weight'].max():.3f}]")
    
    logger.info("\nGraph construction complete!")


if __name__ == '__main__':
    main()



