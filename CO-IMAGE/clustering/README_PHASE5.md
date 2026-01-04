# Phase 5 — Prune + Cluster the User Similarity Graph

> **Goal:** turn the Phase 4 **user-user similarity graph** into **coordinated user communities** (clusters), with outputs that are **actionable** (who is in each cluster) and **auditable** (why they were clustered).

---

## Table of Contents

- [What Phase 5 Does](#what-phase-5-does)
- [Why Phase 4 and Phase 5 “Go Together”](#why-phase-4-and-phase-5-go-together)
- [Inputs](#inputs)
- [Outputs](#outputs)
- [Core Workflow](#core-workflow)
  - [Step 1 — Edge Thresholding](#step-1--edge-thresholding)
  - [Step 2 — Optional Node Pruning](#step-2--optional-node-pruning)
  - [Step 3 — Community Detection (Clustering)](#step-3--community-detection-clustering)
  - [Step 4 — Post-processing + Ranking + Reporting](#step-4--post-processing--ranking--reporting)
- [Ablations / Comparisons (Research-Friendly)](#ablations--comparisons-research-friendly)
- [Recommended Python Stack](#recommended-python-stack)
- [Data Contract (Phase 4 → Phase 5)](#data-contract-phase-4--phase-5)
- [Success Criteria](#success-criteria)

---

## What Phase 5 Does

Phase 5 takes a **weighted user-user graph** and performs:

1. **Pruning** to reduce noise / false positives  
2. **Community detection** to extract dense groups of likely coordination  
3. **Reporting** to make results interpretable + defensible

If Phase 4 builds the “evidence graph,” Phase 5 summarizes that evidence into **groups**.

---

## Why Phase 4 and Phase 5 “Go Together”

- **Phase 4** answers: “Which users are connected, and how strongly?”
- **Phase 5** answers: “Which groups of users are strongly connected together?”

They’re logically linked (peanut butter + jelly), but it’s still **good engineering** to keep them as separate folders/modules as long as the **data contract** (file format + schema) is stable.

---

## Inputs

From **Phase 4**, you should have (minimum):

### 1) `graph_edges.parquet`
A table of **user-user edges** with weights. Typical columns:

- `src_user` (or `user_id_1`)
- `dst_user` (or `user_id_2`)
- `weight` (coordination strength)

Optional but useful:
- `match_count`
- `avg_sim`
- `topk_avg_sim`
- `time_window_days` (if relevant)
- any other “support” fields that explain the edge

### 2) `graph_nodes.parquet` (optional but recommended)
A table of user nodes and any metadata you want to carry through:

- `user_id`
- optional: `screen_name` (often anonymized later)
- optional: platform, language, etc.

---

## Outputs

Phase 5 should output **clusters + evidence**.

### A) `clusters.parquet`
One row per user:

- `user_id`
- `cluster_id`
- `cluster_size`
- optional: `degree`, `core_number`, `pagerank`, etc.

### B) `cluster_summary.parquet`
One row per cluster:

- `cluster_id`
- `num_users`
- `num_edges_in_cluster`
- `avg_edge_weight`
- `density`
- optional: `top_users_by_degree`

### C) `cluster_edges.parquet`
Edges restricted to within clusters (the “why”):

- `cluster_id`
- `user_id_1`
- `user_id_2`
- `weight`
- optional: `match_count`, `avg_sim`, etc.

### D) Optional: `cluster_reports/cluster_<id>.json`
A “human-readable” report per cluster:

- list of members
- strongest edges
- optional: example media matches that support those edges (traceable back to Phase 3/4)

This is what makes the pipeline **auditable**.

---

## Core Workflow

### Step 1 — Edge Thresholding

**Purpose:** drop weak / likely-coincidental edges.

Common approaches:
- `weight >= w_min`
- and/or `match_count >= m_min`
- and/or composite rule (e.g., `match_count >= 3 AND avg_sim >= 0.85`)

**Output:** `edges_pruned.parquet`

---

### Step 2 — Optional Node Pruning

Prune users that don’t meaningfully participate in coordination structure.

#### Option A) Degree filter (simple)
Keep users with:
- `degree >= d_min`

#### Option B) k-core / core-number (recommended default)
k-core pruning finds dense cores where each node has at least k strong neighbors.

Why k-core is popular:
- strongly aligned with “coordination = dense connectivity”
- easier to explain than betweenness centrality
- generally robust

**Outputs:**
- `nodes_pruned.parquet`
- `edges_pruned.parquet` (filtered to remaining nodes)

---

### Step 3 — Community Detection (Clustering)

Once you’ve pruned, run community detection on the weighted graph.

Recommended algorithms:
- **Leiden** (best default; fast and stable)
- **Louvain** (older; still common)

**Output:** cluster assignment per user (`cluster_id`).

---

### Step 4 — Post-processing + Ranking + Reporting

After clustering, you typically:

1. Remove tiny clusters (e.g., size < 3 or < 5) depending on your precision goals  
2. Compute cluster stats:
   - density
   - avg edge weight
   - number of edges
3. Rank clusters by “suspiciousness” (simple ranking example):
   - high density + high avg weight + moderate/large size

**Outputs:**
- `clusters.parquet`
- `cluster_summary.parquet`
- `cluster_edges.parquet`
- optional: `cluster_reports/`

---

## Ablations / Comparisons (Research-Friendly)

Just like you’re doing **CLIP vs DINOv2** and **FlatIP vs IVF vs HNSW**, you can also do clean ablations in Phase 5.

### 1) Pruning strategy ablation
Compare:
- Edge threshold only
- k-core only
- Edge threshold + k-core (precision-first)

Evaluate:
- number of clusters
- cluster density and avg weights
- stability under parameter changes
- whether clusters remain interpretable

### 2) Clustering algorithm ablation
Compare:
- Leiden vs Louvain

Evaluate:
- runtime
- modularity (or objective score)
- stability (clusters don’t wildly change across small perturbations)

### 3) Edge-weight definition ablation (Phase 4 → Phase 5 bridge)
Compare how you define `weight`:
- `weight = match_count`
- `weight = avg_sim`
- `weight = topk_avg_sim`
- `weight = match_count * avg_sim` (or similar combined score)

This is a strong “pipeline contribution” section: **what edge definition yields the cleanest coordination communities?**

---

## Recommended Python Stack

For practical graph clustering at scale:

- **pandas / pyarrow**: I/O (Parquet)
- **igraph + leidenalg**: fast Leiden clustering
- **networkx**: optional (easy stats + prototyping, slower at very large scale)

If you have very large graphs, prefer **igraph** for performance.

---

## Data Contract (Phase 4 → Phase 5)

Phase 5 assumes:
- Undirected user-user graph edges (or treated as undirected)
- Consistent node identifiers (`user_id`)
- Stable columns for at least:
  - `src_user`, `dst_user`, `weight`

If you change edge definitions later (e.g., weight formula), keep the schema stable so Phase 5 remains plug-and-play.

---

## Success Criteria

A good Phase 5 output is:

- **Actionable:** “Here are clusters of potentially coordinated users.”
- **Auditable:** “Here are the edges and statistics that justify each cluster.”
- **Defensible:** your pruning + clustering choices are supported by ablations and stability checks.
