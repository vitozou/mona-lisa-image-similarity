"""
CLI for M1 Early Fusion

Fuses image and text embeddings into a unified representation.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
import yaml

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: Optional[str] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'config' / 'default.yaml'

    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def fuse_embeddings(
    image_emb_dir: str,
    text_emb_dir: str,
    output_dir: str,
    config: dict
) -> None:
    """
    Fuse image and text embeddings.
    """
    from M1_EARLY_FUSION.fusion.concatenator import EarlyFusionConcatenator
    from M1_EARLY_FUSION.fusion.pca_reducer import PCAReducer
    from M1_EARLY_FUSION.fusion.missing_handler import MissingModalityHandler

    logger.info("Fusing image and text embeddings...")

    # Load image embeddings and metadata
    image_emb_path = Path(image_emb_dir)
    text_emb_path = Path(text_emb_dir)

    # Load all image embeddings
    image_embeddings_list = []
    image_metadata_list = []

    for emb_file in sorted(image_emb_path.glob("embeddings_*.npy")):
        embeddings = np.load(emb_file)
        image_embeddings_list.append(embeddings)

        # Load corresponding metadata
        shard_id = emb_file.stem.split('_')[1]
        meta_file = image_emb_path / f"metadata_{shard_id}.parquet"
        if meta_file.exists():
            metadata = pd.read_parquet(meta_file)
            image_metadata_list.append(metadata)

    if not image_embeddings_list:
        logger.error("No image embeddings found!")
        return

    image_embeddings = np.vstack(image_embeddings_list)
    image_metadata = pd.concat(image_metadata_list, ignore_index=True)

    logger.info(f"Loaded {len(image_embeddings)} image embeddings")

    # Load all text embeddings
    text_embeddings_list = []
    text_metadata_list = []

    for emb_file in sorted(text_emb_path.glob("text_embeddings_*.npy")):
        embeddings = np.load(emb_file)
        text_embeddings_list.append(embeddings)

        # Load corresponding metadata
        shard_id = emb_file.stem.split('_')[-1]
        meta_file = text_emb_path / f"text_metadata_{shard_id}.parquet"
        if meta_file.exists():
            metadata = pd.read_parquet(meta_file)
            text_metadata_list.append(metadata)

    if not text_embeddings_list:
        logger.error("No text embeddings found!")
        return

    text_embeddings = np.vstack(text_embeddings_list)
    text_metadata = pd.concat(text_metadata_list, ignore_index=True)

    logger.info(f"Loaded {len(text_embeddings)} text embeddings")

    # Align embeddings by post_id
    # Create mapping from image metadata
    image_post_ids = image_metadata['post_id'].astype(str).tolist()
    text_post_ids = text_metadata['post_id'].astype(str).tolist()

    # Create index for text embeddings
    text_id_to_idx = {pid: idx for idx, pid in enumerate(text_post_ids)}

    # Align
    aligned_image_emb = []
    aligned_text_emb = []
    aligned_metadata = []
    missing_text_mask = []

    for idx, post_id in enumerate(image_post_ids):
        if post_id in text_id_to_idx:
            text_idx = text_id_to_idx[post_id]
            aligned_image_emb.append(image_embeddings[idx])
            aligned_text_emb.append(text_embeddings[text_idx])
            aligned_metadata.append(image_metadata.iloc[idx].to_dict())

            # Check if text is essentially empty (all zeros)
            is_missing = np.allclose(text_embeddings[text_idx], 0)
            missing_text_mask.append(is_missing)
        else:
            logger.warning(f"Post {post_id} not found in text embeddings, skipping")

    aligned_image_emb = np.array(aligned_image_emb)
    aligned_text_emb = np.array(aligned_text_emb)
    missing_text_mask = np.array(missing_text_mask)

    logger.info(f"Aligned {len(aligned_image_emb)} embeddings")
    logger.info(f"Missing text: {missing_text_mask.sum()} ({missing_text_mask.mean()*100:.1f}%)")

    # Initialize fusion components
    fusion_config = config['fusion']

    # Missing modality handler
    missing_config = fusion_config.get('missing_modality', {})
    missing_handler = MissingModalityHandler(
        strategy=missing_config.get('strategy', 'zero'),
        min_text_length=missing_config.get('min_text_length', 3),
        min_text_tokens=missing_config.get('min_text_tokens', 2)
    )

    # Apply missing modality strategy
    img_emb, txt_emb, valid_indices, meta = missing_handler.apply_strategy(
        aligned_image_emb,
        aligned_text_emb,
        missing_text_mask,
        aligned_metadata
    )

    # Concatenator
    concatenator = EarlyFusionConcatenator(
        image_dim=fusion_config.get('image_dim', 768),
        text_dim=fusion_config.get('text_dim', 768),
        normalize_modalities=fusion_config.get('normalize_modalities', True),
        normalize_fused=fusion_config.get('normalize_fused', True)
    )

    # Fuse embeddings
    fused_emb = concatenator.fuse(img_emb, txt_emb)

    logger.info(f"Fused embeddings shape: {fused_emb.shape}")

    # Optional PCA reduction
    pca_config = fusion_config.get('pca', {})
    if pca_config.get('enabled', False):
        pca = PCAReducer(
            input_dim=fused_emb.shape[1],
            output_dim=pca_config.get('output_dim', 768),
            whiten=pca_config.get('whiten', False),
            random_state=pca_config.get('random_state', 42)
        )

        fused_emb = pca.fit_transform(fused_emb)
        logger.info(f"PCA reduced to: {fused_emb.shape}")
        logger.info(f"Explained variance: {pca.get_total_explained_variance():.4f}")

        # Save PCA model
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        pca.save(output_path / 'pca_model.joblib')

    # Save fused embeddings
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save embeddings
    np.save(output_path / 'fused_embeddings.npy', fused_emb)

    # Save metadata
    if meta is not None:
        meta_df = pd.DataFrame(meta)
    else:
        meta_df = pd.DataFrame(aligned_metadata)

    if valid_indices is not None:
        meta_df = meta_df.iloc[valid_indices].reset_index(drop=True)

    meta_df.to_parquet(output_path / 'fused_metadata.parquet', index=False)

    logger.info(f"Saved {len(fused_emb)} fused embeddings to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Fuse image and text embeddings for M1 Early Fusion pipeline'
    )

    parser.add_argument(
        '--image-emb', '-i',
        required=True,
        help='Path to image embeddings directory'
    )

    parser.add_argument(
        '--text-emb', '-t',
        required=True,
        help='Path to text embeddings directory'
    )

    parser.add_argument(
        '--output', '-o',
        default='output/M1_EARLY_FUSION/fused',
        help='Output directory for fused embeddings'
    )

    parser.add_argument(
        '--config', '-c',
        default=None,
        help='Path to configuration file'
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Fuse embeddings
    fuse_embeddings(args.image_emb, args.text_emb, args.output, config)

    logger.info("Fusion complete!")


if __name__ == '__main__':
    main()
