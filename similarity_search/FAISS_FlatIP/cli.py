"""
CLI script for FAISS FlatIP similarity search.

Performs window-first similarity search with streaming from shards.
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

from similarity_search.FAISS_FlatIP.indexer import WindowIndexer
from similarity_search.FAISS_FlatIP.utils import (
    find_shards_in_time_range,
    load_shard,
    partition_into_windows,
    filter_by_time_window,
    deduplicate_edges
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="FAISS FlatIP similarity search with window-first indexing"
    )
    
    parser.add_argument(
        '--embeddings-dir',
        type=str,
        required=True,
        help='Directory containing Phase 2 embeddings (with shard_manifest.parquet)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/similarity_search/FAISS_FlatIP/',
        help='Output directory for similarity pairs (default: output/similarity_search/FAISS_FlatIP/)'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=50,
        help='Number of nearest neighbors to retrieve per embedding (default: 50)'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.8,
        help='Minimum similarity threshold (default: 0.8)'
    )
    
    parser.add_argument(
        '--time-window-days',
        type=float,
        default=2.0,
        help='Time window size in days (default: 2.0)'
    )
    
    parser.add_argument(
        '--slide-days',
        type=float,
        default=1.0,
        help='Window slide amount in days (default: 1.0, gives 50%% overlap)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1000,
        help='Batch size for querying (default: 1000)'
    )
    
    parser.add_argument(
        '--embedding-dim',
        type=int,
        default=768,
        help='Embedding dimension (default: 768 for CLIP ViT-L/14)'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    embeddings_dir = Path(args.embeddings_dir)
    if not embeddings_dir.exists():
        logger.error(f"Embeddings directory not found: {embeddings_dir}")
        sys.exit(1)
    
    manifest_path = embeddings_dir / "shard_manifest.parquet"
    if not manifest_path.exists():
        logger.error(
            f"shard_manifest.parquet not found in {embeddings_dir}. "
            "Run Phase 2 embedding generation first."
        )
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting similarity search")
    logger.info(f"Embeddings: {embeddings_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Top-k: {args.top_k}, Threshold: {args.threshold}")
    logger.info(f"Window: {args.time_window_days} days, Slide: {args.slide_days} days")
    
    # Load shard manifest to determine time range
    manifest = pd.read_parquet(manifest_path)
    manifest['min_timestamp'] = pd.to_datetime(manifest['min_timestamp'])
    manifest['max_timestamp'] = pd.to_datetime(manifest['max_timestamp'])
    
    global_min_time = manifest['min_timestamp'].min()
    global_max_time = manifest['max_timestamp'].max()
    
    logger.info(f"Global time range: {global_min_time} to {global_max_time}")
    
    # Partition into windows
    # Create a dummy metadata df just for partitioning
    dummy_metadata = pd.DataFrame({
        'timestamp_utc': [global_min_time, global_max_time]
    })
    windows = partition_into_windows(
        dummy_metadata,
        window_days=args.time_window_days,
        slide_days=args.slide_days
    )
    
    logger.info(f"Processing {len(windows)} windows")
    
    # Initialize indexer
    indexer = WindowIndexer(embedding_dim=args.embedding_dim)
    
    # Process each window
    window_outputs = []
    for window_idx, (start_time, end_time) in enumerate(tqdm(windows, desc="Processing windows")):
        logger.info(f"Window {window_idx + 1}/{len(windows)}: {start_time} to {end_time}")
        
        # Find shards that overlap this window (using manifest)
        shard_files = find_shards_in_time_range(embeddings_dir, start_time, end_time)
        
        if not shard_files:
            logger.warning(f"No shards found for window {window_idx}")
            continue
        
        logger.info(f"Loading {len(shard_files)} shards for window {window_idx}")
        
        # Load and filter shards
        all_embeddings = []
        all_metadata = []
        
        for emb_file, meta_file in shard_files:
            embeddings, metadata = load_shard(emb_file, meta_file)
            
            # Filter to time window using boolean mask
            timestamps = pd.to_datetime(metadata['timestamp_utc'])
            mask = (timestamps >= start_time) & (timestamps <= end_time)
            
            if not mask.any():
                continue
            
            # Filter both embeddings and metadata using same mask
            embeddings_filtered = embeddings[mask.values]
            metadata_filtered = metadata[mask].reset_index(drop=True)
            
            all_embeddings.append(embeddings_filtered)
            all_metadata.append(metadata_filtered)
        
        if not all_embeddings:
            logger.warning(f"No embeddings in window {window_idx} after filtering")
            continue
        
        # Concatenate (only for this window - memory bounded)
        window_embeddings = np.vstack(all_embeddings)
        window_metadata = pd.concat(all_metadata, ignore_index=True)
        
        logger.info(f"Window {window_idx}: {len(window_embeddings)} embeddings")
        
        # Find similar pairs in window
        pairs_df = indexer.find_similar_pairs_in_window(
            window_embeddings,
            window_metadata,
            k=args.top_k,
            threshold=args.threshold
        )
        
        if len(pairs_df) == 0:
            logger.info(f"No pairs found in window {window_idx}")
            continue
        
        # Deduplicate within window
        pairs_df = deduplicate_edges(pairs_df)
        
        # Add window ID
        pairs_df['window_id'] = window_idx
        
        # Write incremental output
        window_output_file = output_dir / f"pairs_window_{window_idx:04d}.parquet"
        pairs_df.to_parquet(window_output_file, index=False)
        window_outputs.append(window_output_file)
        
        logger.info(f"Window {window_idx}: {len(pairs_df)} pairs -> {window_output_file}")
    
    # Combine window outputs and global deduplication
    logger.info("Combining window outputs and deduplicating...")
    
    if not window_outputs:
        logger.warning("No window output files found")
        sys.exit(1)
    
    all_pairs = pd.concat(
        [pd.read_parquet(f) for f in window_outputs],
        ignore_index=True
    )
    
    logger.info(f"Total pairs before global deduplication: {len(all_pairs)}")
    
    # Global deduplication: keep max similarity per unique pair
    # Pairs are already stored as (min_id, max_id) from window-level dedup
    all_pairs = all_pairs.sort_values('similarity', ascending=False)
    all_pairs = all_pairs.drop_duplicates(
        subset=['media_id_1', 'media_id_2'],
        keep='first'  # Keep highest similarity (first after sort descending)
    )
    
    logger.info(f"Total pairs after global deduplication: {len(all_pairs)}")
    
    # Write final combined output
    final_output = output_dir / "similarity_pairs.parquet"
    all_pairs.to_parquet(final_output, index=False)
    logger.info(f"Wrote final output: {final_output}")
    
    # Write JSON sample
    sample = all_pairs.head(100)
    sample_json = output_dir / "similarity_pairs_sample.json"
    sample.to_json(sample_json, orient='records', indent=2)
    logger.info(f"Wrote JSON sample: {sample_json}")
    
    logger.info("Similarity search complete!")


if __name__ == '__main__':
    main()

