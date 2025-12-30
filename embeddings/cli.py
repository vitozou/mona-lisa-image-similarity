"""
CLI script for generating image embeddings.

Reads scraper output, processes images in batches, and writes sharded embeddings
and metadata to disk.
"""

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from embeddings.image.CLIP.encoder import CLIPImageEncoder
from embeddings.image.CLIP.shard_manager import ShardManager
from embeddings.image.utils import (
    read_scraper_data,
    hash_image_path,
    validate_image
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate CLIP embeddings for images from scraper output"
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to scraper output file (CSV or Parquet)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/embeddings/image/CLIP/',
        help='Output directory for embeddings and metadata (default: output/embeddings/image/CLIP/)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for image encoding (default: 32)'
    )
    
    parser.add_argument(
        '--shard-size',
        type=int,
        default=10000,
        help='Number of embeddings per shard (default: 10000)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        choices=['cuda', 'cpu'],
        default=None,
        help='Device to use (cuda or cpu). Auto-detects if not specified'
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume processing, skipping already processed images'
    )
    
    parser.add_argument(
        '--model-name',
        type=str,
        default='ViT-L/14',
        help='Model name (CLIP: ViT-L/14, DINOv2: facebook/dinov2-base)'
    )
    
    parser.add_argument(
        '--encoder',
        type=str,
        choices=['clip', 'dinov2'],
        default='clip',
        help='Encoder to use (default: clip)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Reading scraper data from: {args.input}")
    try:
        df = read_scraper_data(str(input_path))
    except Exception as e:
        logger.error(f"Failed to read scraper data: {e}")
        sys.exit(1)
    
    logger.info(f"Loaded {len(df)} records")
    
    # Determine model name defaults based on encoder
    model_name = args.model_name
    if args.encoder == 'dinov2' and model_name == 'ViT-L/14':
        # User didn't override model_name, use DINOv2 default
        model_name = 'facebook/dinov2-base'
    
    # Update output directory if using default and encoder is dinov2
    if args.output_dir == 'output/embeddings/image/CLIP/' and args.encoder == 'dinov2':
        output_dir = Path('output/embeddings/image/DINOv2/')
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize encoder based on selection
    if args.encoder == 'clip':
        logger.info(f"Initializing CLIP encoder with model: {model_name}")
        encoder = CLIPImageEncoder(
            model_name=model_name,
            device=args.device,
            batch_size=args.batch_size
        )
    else:  # dinov2
        from embeddings.image.DINOv2.encoder import DINOv2ImageEncoder
        logger.info(f"Initializing DINOv2 encoder with model: {model_name}")
        encoder = DINOv2ImageEncoder(
            model_name=model_name,
            device=args.device,
            batch_size=args.batch_size
        )
    
    # Initialize shard manager
    shard_manager = ShardManager(
        output_dir=output_dir,
        shard_size=args.shard_size,
        embedding_dim=encoder.get_embedding_dim()
    )
    
    # Get existing media IDs if resuming
    existing_media_ids = set()
    if args.resume:
        existing_media_ids = shard_manager.get_existing_media_ids()
        logger.info(f"Resume mode: found {len(existing_media_ids)} existing embeddings")
    
    # Filter out already processed images if resuming
    if args.resume and existing_media_ids:
        # Generate media_id for each row and filter
        df['media_id'] = df['image_path'].apply(hash_image_path)
        df = df[~df['media_id'].isin(existing_media_ids)]
        logger.info(f"After filtering, {len(df)} images remaining to process")
    else:
        df['media_id'] = df['image_path'].apply(hash_image_path)
    
    # Validate image paths
    logger.info("Validating image paths...")
    valid_mask = df['image_path'].apply(validate_image)
    df_valid = df[valid_mask].copy()
    df_invalid = df[~valid_mask].copy()
    
    if len(df_invalid) > 0:
        logger.warning(f"Skipping {len(df_invalid)} invalid images")
    
    if len(df_valid) == 0:
        logger.warning("No valid images to process")
        sys.exit(0)
    
    logger.info(f"Processing {len(df_valid)} valid images")
    
    # Process in batches
    total_batches = (len(df_valid) + args.batch_size - 1) // args.batch_size
    
    with tqdm(total=len(df_valid), desc="Encoding images") as pbar:
        for batch_start in range(0, len(df_valid), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(df_valid))
            batch_df = df_valid.iloc[batch_start:batch_end]
            
            # Get image paths
            image_paths = batch_df['image_path'].tolist()
            
            try:
                # Encode images
                embeddings = encoder.encode_images(
                    image_paths,
                    batch_size=len(image_paths),
                    normalize=True
                )
                
                # Prepare metadata
                metadata = []
                for idx, row in batch_df.iterrows():
                    meta = {
                        'media_id': row['media_id'],
                        'user_id': str(row['user_id']),
                        'post_id': str(row['post_id']),
                        'timestamp_utc': str(row['timestamp_utc']),
                        'image_path': str(row['image_path']),
                    }
                    # Add image_url if present
                    if 'image_url' in row and pd.notna(row['image_url']):
                        meta['image_url'] = str(row['image_url'])
                    else:
                        meta['image_url'] = None
                    
                    metadata.append(meta)
                
                # Add to shard manager
                shard_manager.add_embeddings(embeddings, metadata)
                
                pbar.update(len(image_paths))
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_start}-{batch_end}: {e}")
                # Continue with next batch
                pbar.update(len(image_paths))
                continue
    
    # Flush any remaining data
    logger.info("Flushing remaining data to disk...")
    shard_manager.flush()
    
    logger.info("Processing complete!")
    logger.info(f"Embeddings saved to: {output_dir}")


if __name__ == '__main__':
    main()

