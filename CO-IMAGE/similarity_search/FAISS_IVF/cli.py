"""
CLI script for FAISS IVF similarity search with day-sharded indexes.

End-to-end pipeline:
1. Load embeddings and metadata
2. Train IVF index (k-means clustering)
3. Build day-sharded IVF indexes
4. Query 48-hour sliding window for similar pairs
5. Aggregate to user-user edges
"""

import argparse
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .indexer import IVFIndexer
from .utils import add_date_key, group_by_date, deduplicate_image_pairs
from similarity_search.common.graph_builder import UserGraphBuilder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_embeddings_and_metadata(embeddings_dir: Path):
    """Load all sharded embeddings and metadata."""
    # Load shard manifest
    manifest_path = embeddings_dir / "shard_manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"shard_manifest.parquet not found in {embeddings_dir}. "
            "Run embedding generation first."
        )

    manifest = pd.read_parquet(manifest_path)

    all_embeddings = []
    all_metadata = []

    for _, row in manifest.iterrows():
        emb_file = embeddings_dir / row['embeddings_file']
        meta_file = embeddings_dir / row['metadata_file']

        if not emb_file.exists() or not meta_file.exists():
            logger.warning(f"Shard files missing: {emb_file} or {meta_file}")
            continue

        embeddings = np.load(emb_file).astype(np.float32)
        metadata = pd.read_parquet(meta_file)

        all_embeddings.append(embeddings)
        all_metadata.append(metadata)

    if not all_embeddings:
        raise ValueError("No embeddings found in directory")

    embeddings = np.vstack(all_embeddings)
    metadata = pd.concat(all_metadata, ignore_index=True)

    # Ensure timestamp is datetime
    metadata['timestamp_utc'] = pd.to_datetime(metadata['timestamp_utc'])

    # Use media_id as image_id if image_id doesn't exist
    if 'image_id' not in metadata.columns and 'media_id' in metadata.columns:
        # Convert media_id hash to int64 for FAISS
        metadata['image_id'] = pd.factorize(metadata['media_id'])[0].astype(np.int64)

    logger.info(f"Loaded {len(embeddings)} embeddings from {len(manifest)} shards")
    return embeddings, metadata


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="FAISS IVF similarity search with day-sharded indexes (cluster-based approximate search)"
    )

    parser.add_argument(
        '--embeddings-dir',
        type=str,
        required=True,
        help='Directory containing embeddings (with shard_manifest.parquet)'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/similarity_search/FAISS_IVF/',
        help='Output directory for results (default: output/similarity_search/FAISS_IVF/)'
    )

    parser.add_argument(
        '--nlist',
        type=int,
        default=128,
        help='Number of IVF clusters (default: 128). Higher = finer partitioning.'
    )

    parser.add_argument(
        '--nprobe',
        type=int,
        default=6,
        help='Number of clusters to search per query (default: 6). Higher = better recall, slower.'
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
        help='Embedding dimension (default: 768 for DINOv2-base/CLIP)'
    )

    parser.add_argument(
        '--min-match-count',
        type=int,
        default=2,
        help='Minimum image matches required for user edge (default: 2)'
    )

    parser.add_argument(
        '--save-image-edges',
        action='store_true',
        help='Save image-level edges for debugging'
    )

    parser.add_argument(
        '--save-indexes',
        action='store_true',
        help='Save day-sharded FAISS indexes to disk'
    )

    args = parser.parse_args()

    # Validate inputs
    embeddings_dir = Path(args.embeddings_dir)
    if not embeddings_dir.exists():
        logger.error(f"Embeddings directory not found: {embeddings_dir}")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FAISS IVF Similarity Search Pipeline (Cluster-based Approximate Search)")
    logger.info("=" * 60)
    logger.info(f"Embeddings: {embeddings_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Parameters: top_k={args.top_k}, threshold={args.threshold}")
    logger.info(f"IVF: nlist={args.nlist}, nprobe={args.nprobe}")

    # Step 1: Load embeddings and metadata
    logger.info("Step 1: Loading embeddings and metadata...")
    embeddings, metadata = load_embeddings_and_metadata(embeddings_dir)

    # Step 2: Create and train IVF indexer
    logger.info("Step 2: Training IVF index (k-means clustering)...")
    indexer = IVFIndexer(
        embedding_dim=args.embedding_dim,
        nlist=args.nlist,
        nprobe=args.nprobe
    )
    indexer.train(embeddings)

    # Step 3: Add date keys and group by day
    logger.info("Step 3: Grouping embeddings by day...")
    metadata = add_date_key(metadata)
    day_groups = group_by_date(embeddings, metadata)

    # Step 4: Build day-sharded IVF indexes
    logger.info("Step 4: Building day-sharded IVF indexes...")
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

    # Step 5: Find similar pairs with 48h sliding window
    logger.info("Step 5: Finding similar image pairs (48h sliding window)...")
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
        sys.exit(0)

    # Deduplicate image pairs
    pairs_df = deduplicate_image_pairs(pairs_df)
    logger.info(f"Found {len(pairs_df)} unique image pairs")

    if args.save_image_edges:
        image_edges_path = output_dir / "image_edges.parquet"
        pairs_df.to_parquet(image_edges_path, index=False)
        logger.info(f"Saved image edges to {image_edges_path}")

    # Step 6: Build user graph
    logger.info("Step 6: Building user-user graph...")
    graph_builder = UserGraphBuilder(min_match_count=args.min_match_count)
    graph_builder.add_image_pairs(pairs_df)

    user_edges = graph_builder.get_user_edges()

    if user_edges.empty:
        logger.warning(f"No user edges with >= {args.min_match_count} matches")
    else:
        # Save user edges
        user_edges_csv = output_dir / "user_edges.csv"
        user_edges.to_csv(user_edges_csv, index=False)
        logger.info(f"Saved {len(user_edges)} user edges to {user_edges_csv}")

        user_edges_parquet = output_dir / "user_edges.parquet"
        user_edges.to_parquet(user_edges_parquet, index=False)

    # Print stats
    stats = graph_builder.get_stats()
    logger.info("=" * 60)
    logger.info("Pipeline Complete!")
    logger.info(f"Total image matches: {stats['total_image_matches']}")
    logger.info(f"Total user pairs: {stats['total_user_pairs']}")
    logger.info(f"Strong user edges (>= {args.min_match_count} matches): {stats['strong_pairs']}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
