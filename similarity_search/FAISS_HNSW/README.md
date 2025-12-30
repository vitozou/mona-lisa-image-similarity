# FAISS HNSW Similarity Search Module

Day-sharded HNSW indexing with 48-hour sliding window queries for the Co-Image coordination network pipeline.

## Overview

This module implements the **DINOv2 + HNSW** alternative pipeline for detecting coordinated image sharing:

1. **Day-sharded HNSW indexes** - Build separate FAISS HNSW indexes per day to avoid deletions and support efficient time-window queries
2. **48-hour sliding window** - For each image, query only images from the preceding 48 hours
3. **User graph construction** - Aggregate image matches into user-user edges with configurable thresholds

## Usage

### End-to-End Pipeline

```bash
# Activate virtual environment first
.\venv\Scripts\Activate.ps1

# Run the HNSW similarity search pipeline
python -m similarity_search.FAISS_HNSW.cli \
    --embeddings-dir output/embeddings/image/DINOv2/ \
    --output-dir output/similarity_search/FAISS_HNSW/ \
    --top-k 50 \
    --threshold 0.8 \
    --min-match-count 2 \
    --save-image-edges
```

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--top-k` | 50 | Neighbors per image |
| `--per-shard-k` | 200 | Over-retrieval per day shard |
| `--threshold` | 0.8 | Minimum cosine similarity |
| `--M` | 32 | HNSW connections per layer |
| `--efConstruction` | 200 | Build-time search depth |
| `--efSearch` | 64 | Query-time search depth |
| `--min-match-count` | 2 | Min image matches for user edge |

## Output Files

- `user_edges.csv` - User-user coordination graph (user_a, user_b, weight, match_count)
- `user_edges.parquet` - Same as above in Parquet format
- `image_edges.parquet` - (Optional) Image-level matches for debugging
- `indexes/{date_key}.faiss` - (Optional) Saved day-sharded indexes

## Module Structure

```
FAISS_HNSW/
├── __init__.py
├── indexer.py       # HNSWIndexer class
├── utils.py         # Date sharding utilities
├── graph_builder.py # UserGraphBuilder class
├── cli.py           # End-to-end pipeline CLI
└── README.md        # This file
```

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│              LOAD EMBEDDINGS (from Phase 2)                │
│  • Load sharded embeddings + metadata                      │
│  • Add date_key = YYYY-MM-DD from timestamp_utc            │
└────────────────────────┬───────────────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────────────┐
│              BUILD DAY-SHARDED INDEXES                     │
│  • Group embeddings by date_key                            │
│  • Build IndexHNSWFlat + IndexIDMap2 per day               │
└────────────────────────┬───────────────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────────────┐
│              48-HOUR SLIDING WINDOW QUERY                  │
│  • Process images in timestamp order                       │
│  • Query day(t), day(t-1), day(t-2) shards                 │
│  • Filter: window_start <= ts_candidate < query_ts         │
│  • Skip same-user matches                                  │
└────────────────────────┬───────────────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────────────┐
│              USER GRAPH CONSTRUCTION                       │
│  • Aggregate image matches per user pair                   │
│  • weight = sum(sim) / count                               │
│  • Filter: count >= min_match_count                        │
└────────────────────────┬───────────────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────────────┐
│                     OUTPUTS                                │
│  • user_edges.csv (coordination graph)                     │
│  • image_edges.parquet (optional debugging)                │
└────────────────────────────────────────────────────────────┘
```
