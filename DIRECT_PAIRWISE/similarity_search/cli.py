"""
CLI for DIRECT_PAIRWISE Pipeline - Layer 2: Similarity Search

Finds similar image pairs using FAISS FlatIP (exact brute-force search).
Outputs image-level pairs for Layer 3 (Pair Extraction).

Usage:
    python -m DIRECT_PAIRWISE.similarity_search.cli \
        --embeddings-dir output/embeddings/clip \
        --output-dir output/similarity_search
"""

import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

from .utils import (
    FlatIPIndexer,
    add_date_key,
    group_by_date,
    deduplicate_image_pairs,
    load_embeddings_and_metadata,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Find similar image pairs for DIRECT_PAIRWISE pipeline.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python -m DIRECT_PAIRWISE.similarity_search.cli \\
        --embeddings-dir output/embeddings/clip

    # With custom threshold
    python -m DIRECT_PAIRWISE.similarity_search.cli \\
        --embeddings-dir output/embeddings/clip \\
        --threshold 0.85

    # Save FAISS indexes for debugging
    python -m DIRECT_PAIRWISE.similarity_search.cli \\
        --embeddings-dir output/embeddings/clip \\
        --save-indexes
        """
    )

    parser.add_argument(
        '--embeddings-dir', '-i',
        type=str,
        required=True,
        help='Directory containing embeddings (with shard_manifest.parquet)'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/similarity_search',
        help='Output directory for results (default: output/similarity_search)'
    )

    parser.add_argument(
        '--top-k',
        type=int,
        default=50,
        help='Number of nearest neighbors to retrieve per image (default: 50)'
    )

    parser.add_argument(
        '--per-shard-k',
        type=int,
        default=200,
        help='Over-retrieval per shard before filtering (default: 200)'
    )

    parser.add_argument(
        '--threshold',
        type=float,
        default=0.8,
        help='Minimum similarity threshold (default: 0.8)'
    )

    parser.add_argument(
        '--embedding-dim',
        type=int,
        default=768,
        help='Embedding dimension (default: 768 for CLIP/DINOv2)'
    )

    parser.add_argument(
        '--save-indexes',
        action='store_true',
        help='Save day-sharded FAISS indexes to disk'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input
    embeddings_dir = Path(args.embeddings_dir)
    if not embeddings_dir.exists():
        logger.error(f"Embeddings directory not found: {embeddings_dir}")
        return 1

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("DIRECT_PAIRWISE Layer 2: Similarity Search")
    logger.info("=" * 60)
    logger.info(f"Embeddings: {embeddings_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Parameters: top_k={args.top_k}, threshold={args.threshold}")
    logger.info("Index type: FlatIP (brute-force, 100% recall)")

    # Step 1: Load embeddings and metadata
    logger.info("Step 1: Loading embeddings and metadata...")
    try:
        embeddings, metadata = load_embeddings_and_metadata(embeddings_dir)
    except Exception as e:
        logger.error(f"Failed to load embeddings: {e}")
        return 1

    logger.info(f"Loaded {len(embeddings)} embeddings")

    # Step 2: Add date keys and group by day
    logger.info("Step 2: Grouping embeddings by day...")
    metadata = add_date_key(metadata)
    day_groups = group_by_date(embeddings, metadata)
    logger.info(f"Grouped into {len(day_groups)} day shards")

    # Step 3: Build day-sharded FlatIP indexes
    logger.info("Step 3: Building day-sharded FlatIP indexes...")
    indexer = FlatIPIndexer(embedding_dim=args.embedding_dim)

    day_indices = {}
    index_dir = output_dir / "indexes"

    for date_key, (day_emb, day_meta, day_ids) in tqdm(day_groups.items(), desc="Building indexes"):
        if len(day_emb) == 0:
            continue

        index = indexer.build_day_index(day_emb, day_ids)
        day_indices[date_key] = index

        if args.save_indexes:
            index_dir.mkdir(parents=True, exist_ok=True)
            indexer.save_index(index, str(index_dir / f"{date_key}.faiss"))

    logger.info(f"Built {len(day_indices)} day-sharded indexes")

    # Step 4: Find similar pairs with 48h sliding window
    logger.info("Step 4: Finding similar image pairs (48h sliding window)...")
    pairs_df = indexer.find_similar_pairs(
        embeddings=embeddings,
        metadata=metadata,
        day_indices=day_indices,
        top_k=args.top_k,
        per_shard_k=args.per_shard_k,
        threshold=args.threshold
    )

    if pairs_df.empty:
        logger.warning("No similar pairs found above threshold")
        # Save empty output
        pairs_df.to_parquet(output_dir / 'image_pairs.parquet', index=False)
        return 0

    # Deduplicate image pairs
    pairs_df = deduplicate_image_pairs(pairs_df)
    logger.info(f"Found {len(pairs_df)} unique image pairs")

    # Save image pairs (Layer 2 output)
    pairs_path = output_dir / 'image_pairs.parquet'
    pairs_df.to_parquet(pairs_path, index=False)
    logger.info(f"Saved image pairs to {pairs_path}")

    # Also save as CSV for inspection
    csv_path = output_dir / 'image_pairs.csv'
    pairs_df.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to {csv_path}")

    # Print statistics
    logger.info("=" * 60)
    logger.info("Layer 2 Complete!")
    logger.info(f"Total image pairs: {len(pairs_df)}")
    logger.info(f"Unique users in pairs: {len(set(pairs_df['user_id_1']) | set(pairs_df['user_id_2']))}")
    logger.info(f"Similarity range: {pairs_df['similarity'].min():.3f} - {pairs_df['similarity'].max():.3f}")
    logger.info(f"Average similarity: {pairs_df['similarity'].mean():.3f}")
    logger.info("=" * 60)
    logger.info(f"Output saved to {output_dir}")
    logger.info("Ready for Layer 3 (Pair Extraction)")

    return 0


if __name__ == '__main__':
    sys.exit(main())
