#!/bin/bash
set -e

# Activate venv
source venv/bin/activate

# Input config
IMAGE_DIR="/Users/vito/Documents/Research/twitterImageExtractor/test_images"
INPUT_CSV="input_data/test_images.csv"

# Step 0: Generate Manifest
rm -f "$INPUT_CSV"
echo "Generating manifest from $IMAGE_DIR (full dataset)..."
python3 scripts/generate_test_manifest.py --image-dir "$IMAGE_DIR" --output "$INPUT_CSV"

# Step 1: Embeddings
echo "Running Phase 2: Embeddings..."
python3 embeddings/cli.py \
  --input "$INPUT_CSV" \
  --output-dir output/embeddings/image/CLIP_test \
  --encoder clip \
  --batch-size 8 \
  --shard-size 1000

# Step 2: Search (FlatIP)
echo "Running Phase 3: Search (FAISS FlatIP)..."
python3 similarity_search/FAISS_FlatIP/cli.py \
  --embeddings-dir output/embeddings/image/CLIP_test \
  --output-dir output/similarity_search/FAISS_FlatIP_test \
  --top-k 10 \
  --threshold 0.5 \
  --time-window-days 30 \
  --slide-days 15

# Step 3: Search (HNSW)
echo "Running Phase 3: Search (FAISS HNSW)..."
python3 similarity_search/FAISS_HNSW/cli.py \
  --embeddings-dir output/embeddings/image/CLIP_test \
  --output-dir output/similarity_search/FAISS_HNSW_test \
  --top-k 10 \
  --threshold 0.5 \
  --min-match-count 1 \
  --save-image-edges \
  --save-indexes

echo "Pipeline finished successfully."
