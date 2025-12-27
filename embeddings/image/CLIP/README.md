# CLIP Image Embeddings

This module provides CLIP-based image encoding functionality for the Co-Image project. It uses CLIP ViT-L/14 to generate L2-normalized embeddings suitable for cosine similarity calculations.

## Overview

The CLIP encoder converts images into high-dimensional vector representations (embeddings) that capture semantic and visual features. These embeddings can then be used to find similar images through cosine similarity calculations.

**Key Features:**
- CLIP ViT-L/14 model (768-dimensional embeddings)
- Automatic L2 normalization for cosine similarity
- Batch processing for efficiency
- Sharded storage for scalability
- GPU/CPU auto-detection

## File Structure

```
CLIP/
├── README.md           # This file
├── __init__.py         # Package exports
├── encoder.py          # CLIPImageEncoder class
└── shard_manager.py    # ShardManager for storing embeddings
```

## Components

### 1. CLIPImageEncoder (`encoder.py`)

The main encoder class that loads the CLIP model and processes images.

**Key Methods:**
- `encode_single(image_path)`: Encode a single image
- `encode_images(image_paths, batch_size=32)`: Encode multiple images in batches
- `get_embedding_dim()`: Get the embedding dimension (768 for ViT-L/14)

**Example Usage:**
```python
from embeddings.image.CLIP.encoder import CLIPImageEncoder

# Initialize encoder (auto-detects GPU/CPU)
encoder = CLIPImageEncoder(model_name="ViT-L/14")

# Encode a single image
embedding = encoder.encode_single("path/to/image.jpg")
print(f"Embedding shape: {embedding.shape}")  # (768,)
print(f"L2 norm: {np.linalg.norm(embedding)}")  # ~1.0

# Encode multiple images
embeddings = encoder.encode_images(
    ["image1.jpg", "image2.jpg", "image3.jpg"],
    batch_size=32
)
print(f"Embeddings shape: {embeddings.shape}")  # (3, 768)
```

### 2. ShardManager (`shard_manager.py`)

Manages sharded storage of embeddings and metadata for efficient handling of large datasets.

**Features:**
- Shards embeddings by count (default: 10,000 per shard)
- Stores embeddings as `.npy` files (binary, efficient)
- Stores metadata as `.parquet` files (columnar, fast)
- Maintains index for fast lookups
- Supports resume mode (skip already processed images)

**Output Files:**
- `embeddings_XXXX.npy`: Binary NumPy arrays with embedding vectors
- `metadata_XXXX.parquet`: Metadata (user_id, post_id, timestamp, etc.)
- `index.parquet`: Lookup table for fast retrieval

**Example Usage:**
```python
from embeddings.image.CLIP.shard_manager import ShardManager
import numpy as np

# Initialize shard manager
shard_manager = ShardManager(
    output_dir="output/embeddings/image/CLIP/",
    shard_size=10000,
    embedding_dim=768
)

# Add embeddings
embeddings = np.array([[0.1, 0.2, ...], [0.3, 0.4, ...]])  # Shape: (N, 768)
metadata = [
    {
        'media_id': 'abc123...',
        'user_id': 'user1',
        'post_id': 'post1',
        'timestamp_utc': '2024-01-15T10:30:00Z',
        'image_path': '/path/to/image1.jpg'
    },
    # ... more metadata
]

shard_manager.add_embeddings(embeddings, metadata)

# Flush remaining data
shard_manager.flush()

# Retrieve an embedding
embedding = shard_manager.get_embedding('abc123...')
```

## CLI Usage

The full pipeline can be run via the CLI script:

```bash
python -m embeddings.cli \
    --input <scraper_output.csv> \
    --output-dir output/embeddings/image/CLIP/ \
    --batch-size 32 \
    --shard-size 10000 \
    [--device cuda|cpu] \
    [--resume]
```

**Arguments:**
- `--input`: Path to scraper output file (CSV or Parquet)
- `--output-dir`: Directory to store embeddings (default: `output/embeddings/image/CLIP/`)
- `--batch-size`: Number of images to process per batch (default: 32)
- `--shard-size`: Number of embeddings per shard file (default: 10,000)
- `--device`: Force CPU or CUDA (auto-detects if not specified)
- `--resume`: Skip already processed images (checks existing embeddings)

**Input Format (CSV/Parquet):**
The input file must contain these columns:
- `user_id`: User identifier
- `post_id`: Post identifier
- `timestamp_utc`: ISO-8601 timestamp
- `image_path`: Path to the image file
- `image_url`: Original URL (optional)

**Example Input CSV:**
```csv
user_id,post_id,timestamp_utc,image_url,image_path
user123,post456,2024-01-15T10:30:00Z,https://...,/path/to/image1.jpg
user789,post012,2024-01-15T11:00:00Z,https://...,/path/to/image2.jpg
```

## Output Format

**Default Output Location:** `output/embeddings/image/CLIP/`

After processing, the output directory will contain:

### Embedding Files (`.npy`)
- **Format**: Binary NumPy arrays (float32)
- **Shape**: `(N, 768)` where N is the number of embeddings in the shard
- **Content**: L2-normalized embedding vectors
- **Location**: `output/embeddings/image/CLIP/embeddings_0000.npy`, `embeddings_0001.npy`, etc.
- **Example**: `embeddings_0000.npy` contains first 10,000 embeddings

### Metadata Files (`.parquet`)
- **Format**: Parquet (columnar, efficient)
- **Location**: `output/embeddings/image/CLIP/metadata_0000.parquet`, `metadata_0001.parquet`, etc.
- **Columns**:
  - `media_id`: SHA256 hash of image_path
  - `user_id`: User identifier
  - `post_id`: Post identifier
  - `timestamp_utc`: ISO-8601 timestamp
  - `image_path`: Path to original image
  - `image_url`: Original URL (if available)
  - `shard_id`: Which shard file contains the embedding
  - `embedding_idx`: Index within the shard
- **Example**: `metadata_0000.parquet` contains metadata for first 10,000 embeddings

### Index File (`index.parquet`)
- **Purpose**: Fast lookup table
- **Location**: `output/embeddings/image/CLIP/index.parquet`
- **Columns**: `media_id`, `shard_id`, `embedding_idx`
- **Usage**: Quickly find which shard contains a specific embedding

## Loading Output Data

### Load Embeddings
```python
import numpy as np

# Load a shard
embeddings = np.load("output/embeddings/image/CLIP/embeddings_0000.npy")
print(f"Shape: {embeddings.shape}")  # (10000, 768)
```

### Load Metadata
```python
import pandas as pd

# Load metadata
metadata = pd.read_parquet("output/embeddings/image/CLIP/metadata_0000.parquet")
print(metadata.head())
```

### Find Specific Embedding
```python
import pandas as pd
import numpy as np

# Load index
index = pd.read_parquet("output/embeddings/image/CLIP/index.parquet")

# Find embedding location
media_id = "abc123..."
row = index[index['media_id'] == media_id].iloc[0]
shard_id = row['shard_id']
embedding_idx = row['embedding_idx']

# Load the specific embedding
embeddings = np.load(f"output/embeddings/image/CLIP/embeddings_{shard_id:04d}.npy")
embedding = embeddings[embedding_idx]
```

## Technical Details

### Model
- **Model**: CLIP ViT-L/14 (Vision Transformer Large, patch size 14)
- **Embedding Dimension**: 768
- **Library**: `open-clip-torch`
- **Pretrained Weights**: OpenAI

### Normalization
All embeddings are L2-normalized to unit length (norm = 1.0). This enables:
- **Cosine similarity** = dot product (fast computation)
- Fair comparison regardless of original embedding magnitude
- Standard practice for similarity search

### Performance
- **GPU**: Automatically uses CUDA if available (much faster)
- **CPU**: Falls back to CPU if no GPU (slower but works)
- **Batch Processing**: Processes multiple images simultaneously
- **Memory**: Efficient batching prevents out-of-memory errors

### Sharding Strategy
- **Default**: 10,000 embeddings per shard
- **Why**: Balances file size, loading speed, and memory usage
- **Configurable**: Can adjust `--shard-size` based on needs

## Dependencies

Required packages (see `embeddings/requirements.txt`):
- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `open-clip-torch>=2.20.0`
- `numpy>=1.24.0`
- `pandas>=2.0.0`
- `pyarrow>=12.0.0`
- `Pillow>=10.0.0`
- `tqdm>=4.65.0`

Install with:
```bash
pip install -r embeddings/requirements.txt
```

## Testing

### Quick Test with Single Image
```python
from embeddings.image.CLIP.encoder import CLIPImageEncoder
import numpy as np

encoder = CLIPImageEncoder()
embedding = encoder.encode_single("path/to/test/image.jpg")

print(f"Shape: {embedding.shape}")  # (768,)
print(f"Norm: {np.linalg.norm(embedding)}")  # ~1.0
```

### Test Full Pipeline
1. Create a test CSV with one image:
   ```csv
   user_id,post_id,timestamp_utc,image_path
   test_user,test_post,2024-01-15T10:30:00Z,/path/to/test/image.jpg
   ```

2. Run CLI:
   ```bash
   python -m embeddings.cli --input test.csv --output-dir test_output/
   ```

3. Check output:
   ```bash
   ls test_output/
   # Should see: embeddings_0000.npy, metadata_0000.parquet, index.parquet
   ```

## Troubleshooting

### "CUDA out of memory"
- Reduce `--batch-size` (try 16 or 8)
- Process fewer images at once

### "Image not found"
- Check that `image_path` in input CSV is correct
- Use absolute paths if relative paths don't work

### "No module named 'embeddings'"
- Run from project root directory
- Or add project root to `PYTHONPATH`

### Slow Processing on CPU
- This is expected - GPU is much faster
- Consider using a GPU-enabled machine for large datasets
- Reduce batch size if CPU memory is limited

## Next Steps

After generating embeddings, proceed to:
- **Phase 3**: Similarity Search (FAISS/HNSW)
- The `.npy` files can be directly loaded into FAISS indexes
- Use `index.parquet` to map embeddings back to original images/users

## See Also

- Main project README: `README.md`
- CLI documentation: `embeddings/cli.py`
- Shared utilities: `embeddings/image/utils.py`

