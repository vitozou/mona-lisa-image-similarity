# FAISS FlatIP Similarity Search

This module provides window-first similarity search using FAISS FlatIP (exact inner product search) for finding similar images within time-bounded windows.

## Overview

The FAISS FlatIP similarity search:
- Uses **window-first indexing**: partitions data into 2-day sliding windows and builds indexes per window
- Employs **memory-safe streaming**: loads only shards that overlap each window (no full dataset concatenation)
- Performs **exact search**: FAISS FlatIP with inner product on L2-normalized vectors (cosine similarity)
- Applies **similarity thresholding**: filters pairs below threshold (default: 0.8)
- Handles **deduplication**: both window-level and global deduplication across overlapping windows

## Key Design Decisions

### Window-First Indexing

**Why not post-filtering?**
- Post-filtering (query globally, then filter by time) can miss true in-window neighbors if they rank outside global top-k
- Window-first ensures we only compare items that could plausibly be coordinated (within 2-day window)
- More faithful to research claim: "we only check items that might have coordinated in a 2-day interval"

**How it works:**
1. Partition data into 2-day sliding windows (default: 1-day slide = 50% overlap)
2. For each window, build FAISS FlatIP index only on embeddings in that window
3. Query all embeddings within the window
4. Filter by similarity threshold
5. Deduplicate edges (window-level)

We use UTC timestamps and a 2-day window with 1-day slide (50% overlap) to avoid boundary effects. Overlap ensures that coordination events occurring near window boundaries are not missed.

### Memory-Safe Streaming

**Problem with concatenation:**
- Even with sharded files, loading all shards and concatenating can exceed RAM for large datasets
- Example: 100 shards × 10,000 embeddings × 768 dims × 4 bytes = ~3GB just for embeddings

**Streaming solution:**
- Use `shard_manifest.parquet` (created in Phase 2) to identify relevant shards per window
- Load only shards that overlap current time window
- Process windows sequentially
- Memory stays bounded regardless of total dataset size

We rely on a shard manifest (`shard_manifest.parquet`) storing per-shard min_ts/max_ts so window-to-shard lookup is O(#shards) without scanning all metadata files.

### Shard Manifest

**Efficient lookup:**
- `shard_manifest.parquet` contains time bounds (min_ts, max_ts) per shard
- O(1) manifest load + O(n) in-memory filter (n = number of shards)
- **Before**: O(n) metadata file opens per window (slow)
- **After**: O(1) manifest load per window (~100x faster)

## File Structure

```
similarity_search/
├── FAISS_FlatIP/
│   ├── __init__.py
│   ├── indexer.py          # WindowIndexer class
│   ├── utils.py             # Shard loading, window partitioning, deduplication
│   ├── cli.py               # CLI script
│   └── README.md            # This file
└── eval_ann.py              # Evaluation module for ANN comparisons
```

## Components

### 1. WindowIndexer (`indexer.py`)

**WindowIndexer class:**
- Builds FAISS FlatIP index for a specific time window
- Queries top-k neighbors within window
- Filters by similarity threshold
- Handles self-match removal (queries k+1, removes self)

**Key methods:**
- `build_window_index(embeddings)`: Builds IndexFlatIP for window
- `query_window(index, query_embeddings, k, remove_self=True)`: Queries within window
- `find_similar_pairs_in_window(embeddings, metadata, k, threshold)`: Complete pipeline for window

### 2. Utilities (`utils.py`)

**Shard loading:**
- `find_shards_in_time_range(embeddings_dir, start_time, end_time)`: Uses shard_manifest for efficient lookup
- `load_shard(embedding_file, metadata_file)`: Loads single shard

**Window partitioning:**
- `partition_into_windows(metadata_df, window_days, slide_days)`: Creates sliding windows
- `filter_by_time_window(metadata_df, start_time, end_time)`: Filters to time window

**Edge deduplication:**
- `deduplicate_edges(pairs_df)`: Ensures (min_id, max_id) format and removes duplicates

### 3. CLI Script (`cli.py`)

**Command-line interface:**
```bash
python -m similarity_search.FAISS_FlatIP.cli \
    --embeddings-dir output/embeddings/image/CLIP/ \
    --output-dir output/similarity_search/FAISS_FlatIP/ \
    --top-k 50 \
    --threshold 0.8 \
    --time-window-days 2.0 \
    --slide-days 1.0
```

**Arguments:**
- `--embeddings-dir`: Directory with Phase 2 embeddings (must have `shard_manifest.parquet`)
- `--output-dir`: Output directory for similarity pairs
- `--top-k`: Number of neighbors per embedding (default: 50)
- `--threshold`: Minimum similarity threshold (default: 0.8)
- `--time-window-days`: Window size in days (default: 2.0)
- `--slide-days`: Window slide amount (default: 1.0, gives 50% overlap)
- `--embedding-dim`: Embedding dimension (default: 768 for CLIP ViT-L/14)

**Note:** Threshold τ and top-k are treated as tunable hyperparameters; we report sensitivity curves on τ and k.

## Usage

### Basic Usage

```bash
python -m similarity_search.FAISS_FlatIP.cli \
    --embeddings-dir output/embeddings/image/CLIP/ \
    --output-dir output/similarity_search/FAISS_FlatIP/
```

### Programmatic Usage

```python
from similarity_search.FAISS_FlatIP.indexer import WindowIndexer
from similarity_search.FAISS_FlatIP.utils import (
    find_shards_in_time_range,
    load_shard,
    filter_by_time_window
)
import pandas as pd

# Initialize indexer
indexer = WindowIndexer(embedding_dim=768)

# Find shards for a time window
start_time = pd.Timestamp('2024-01-01')
end_time = pd.Timestamp('2024-01-03')
shard_files = find_shards_in_time_range('output/embeddings/image/CLIP/', start_time, end_time)

# Load and filter shards
all_embeddings = []
all_metadata = []
for emb_file, meta_file in shard_files:
    embeddings, metadata = load_shard(emb_file, meta_file)
    metadata_filtered = filter_by_time_window(metadata, start_time, end_time)
    # ... filter embeddings to match metadata ...
    all_embeddings.append(embeddings_filtered)
    all_metadata.append(metadata_filtered)

# Find similar pairs
window_embeddings = np.vstack(all_embeddings)
window_metadata = pd.concat(all_metadata)
pairs = indexer.find_similar_pairs_in_window(
    window_embeddings,
    window_metadata,
    k=50,
    threshold=0.8
)
```

## Output Format

**Location**: `output/similarity_search/FAISS_FlatIP/`

**Files:**
- `pairs_window_XXXX.parquet`: Incremental output per window
- `similarity_pairs.parquet`: Final combined output (after global deduplication)
- `similarity_pairs_sample.json`: JSON sample (first 100 pairs) for inspection

**Schema:**
- `media_id_1`, `media_id_2`: Media identifiers (min, max for deduplication)
- `similarity`: Cosine similarity score (inner product, range [-1, 1])
- `user_id_1`, `user_id_2`: User identifiers
- `post_id_1`, `post_id_2`: Post identifiers
- `timestamp_1`, `timestamp_2`: ISO-8601 timestamps (UTC)
- `time_diff_hours`: Time difference in hours
- `window_id`: Which time window this pair came from
- `image_path_1`, `image_path_2`: Image paths (if available)

All timestamps are normalized to UTC before windowing.

## Global Deduplication

Because windows overlap, the same pair may be found in multiple windows. The CLI:
1. Processes all windows and writes incremental outputs
2. Combines all window outputs
3. Performs global deduplication: keeps highest similarity per unique (media_id_1, media_id_2) pair
4. Writes final `similarity_pairs.parquet`

Because windows overlap, the same edge may appear in multiple windows; we perform a final global deduplication on (media_id_1, media_id_2), keeping the maximum similarity.

## Dependencies

- `faiss-cpu>=1.7.4` (or `faiss-gpu` for GPU support)
- `numpy>=1.24.0`
- `pandas>=2.0.0`
- `pyarrow>=12.0.0`

Install with:
```bash
pip install -r similarity_search/requirements.txt
```

## Performance

**Shard Manifest:**
- ~100x faster than opening all metadata files per window
- O(1) manifest load + O(n) in-memory filter

**Memory:**
- Bounded by window size, not total dataset size
- Only loads shards overlapping current window

**Query Speed:**
- FAISS FlatIP is exact search (no approximation)
- GPU FAISS can be much faster if available

## Evaluation Module

The `similarity_search/eval_ann.py` module provides evaluation hooks for comparing ANN methods:

```python
from similarity_search.eval_ann import ANNEvaluator

evaluator = ANNEvaluator()

# Compare IVF vs FlatIP
recall = evaluator.evaluate_recall_at_k(ivf_index, flatip_index, queries, k=50)
qps = evaluator.measure_qps(ivf_index, queries, k=50)
memory = evaluator.measure_memory_usage(ivf_index)
```

**Metrics:**
- **Recall@k**: Fraction of exact top-k found by approximate method. Recall@k is computed as the average overlap between approximate and exact top-k neighbor ID sets across a query subset; FlatIP provides the exact ('oracle') neighbors. Order does not matter—we compare sets of IDs.
- **QPS**: Queries per second
- **Latency**: Query time statistics (mean, median, p95, p99)
- **Build time**: Index construction time
- **Memory usage**: Index size in RAM

## Troubleshooting

### "shard_manifest.parquet not found"
- Run Phase 2 embedding generation first
- The manifest is created automatically by `ShardManager`

### "No shards found for window"
- Check that embeddings exist in the time range
- Verify `shard_manifest.parquet` has correct time bounds

### Memory errors
- Reduce `--time-window-days` or `--slide-days`
- Process fewer windows at a time
- Use smaller batch sizes

### Slow performance
- Use GPU FAISS (`faiss-gpu`) if available
- Reduce `--top-k` if not needed
- Increase `--threshold` to filter more aggressively

## Next Steps

After generating similarity pairs, proceed to:
- **Phase 4**: Build User Similarity Graph (convert pairs to user-user edges)
- Use `similarity_pairs.parquet` as input for graph construction

## See Also

- Main project README: `README.md`
- Phase 2 embeddings: `embeddings/image/CLIP/README.md`
- Evaluation module: `similarity_search/eval_ann.py`

