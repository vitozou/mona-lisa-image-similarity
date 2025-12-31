"""
FAISS FlatIP indexer for window-first similarity search.

Builds FAISS indexes per time window and queries for similar pairs.
"""

import numpy as np
import pandas as pd
import faiss
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class WindowIndexer:
    """
    Builds FAISS FlatIP indexes for time windows and queries for similar pairs.
    
    Uses window-first indexing: builds index only on embeddings within a time window,
    then queries within that window to find similar pairs.
    """
    
    def __init__(self, embedding_dim: int = 768):
        """
        Initialize window indexer.
        
        Args:
            embedding_dim: Dimension of embeddings (default: 768 for CLIP ViT-L/14)
        """
        self.embedding_dim = embedding_dim
    
    def build_window_index(self, embeddings: np.ndarray) -> faiss.Index:
        """
        Build FAISS FlatIP index for a time window.
        
        Args:
            embeddings: numpy array of shape (N, embedding_dim) with L2-normalized embeddings
            
        Returns:
            FAISS IndexFlatIP index
        """
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {embeddings.shape[1]}"
            )
        
        # Ensure embeddings are float32 and contiguous
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        
        # Build FlatIP index (inner product for L2-normalized vectors = cosine similarity)
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings)
        
        logger.info(f"Built FAISS FlatIP index with {index.ntotal} vectors")
        return index
    
    def query_window(
        self,
        index: faiss.Index,
        query_embeddings: np.ndarray,
        k: int,
        remove_self: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Query top-k neighbors within window.
        
        Args:
            index: FAISS index
            query_embeddings: numpy array of shape (N, embedding_dim) to query
            k: Number of neighbors to retrieve
            remove_self: If True, query k+1 and remove self-match
            
        Returns:
            Tuple of (distances, indices) where:
            - distances: shape (N, k) - similarity scores (inner product)
            - indices: shape (N, k) - indices of neighbors in index
        """
        if query_embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {query_embeddings.shape[1]}"
            )
        
        # Ensure float32 and contiguous
        query_embeddings = np.ascontiguousarray(query_embeddings.astype(np.float32))
        
        # Query k+1 if removing self, otherwise just k
        query_k = k + 1 if remove_self else k
        
        # Query
        distances, indices = index.search(query_embeddings, query_k)
        
        # Remove self-matches if requested
        if remove_self:
            n_queries = query_embeddings.shape[0]
            # Create new arrays for result
            new_distances = np.full((n_queries, k), -np.inf, dtype=distances.dtype)
            new_indices = np.full((n_queries, k), -1, dtype=indices.dtype)
            
            for i in range(n_queries):
                # Filter out self-match (indices[i] == i)
                mask = indices[i] != i
                
                # Get filtered results
                valid_dists = distances[i][mask]
                valid_idxs = indices[i][mask]
                
                # Take top k
                n_valid = len(valid_dists)
                take = min(k, n_valid)
                
                new_distances[i, :take] = valid_dists[:take]
                new_indices[i, :take] = valid_idxs[:take]
                
            return new_distances, new_indices
        
        return distances, indices
    
    def find_similar_pairs_in_window(
        self,
        embeddings: np.ndarray,
        metadata: pd.DataFrame,
        k: int,
        threshold: float
    ) -> pd.DataFrame:
        """
        Find similar pairs within a time window.
        
        Builds index, queries all embeddings, filters by threshold, and returns pairs.
        
        Args:
            embeddings: numpy array of shape (N, embedding_dim) with L2-normalized embeddings
            metadata: DataFrame with metadata (must have same length as embeddings)
            k: Number of neighbors to retrieve per embedding
            threshold: Minimum similarity threshold (inner product)
            
        Returns:
            DataFrame with similarity pairs containing:
            - media_id_1, media_id_2: Media identifiers
            - similarity: Similarity score (inner product)
            - user_id_1, user_id_2: User identifiers
            - post_id_1, post_id_2: Post identifiers
            - timestamp_1, timestamp_2: Timestamps
            - time_diff_hours: Time difference in hours
            - image_path_1, image_path_2: Image paths (if available)
        """
        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Length mismatch: {len(embeddings)} embeddings but {len(metadata)} metadata records"
            )
        
        if len(embeddings) == 0:
            return pd.DataFrame()
        
        # Build index for this window
        index = self.build_window_index(embeddings)
        
        # Query all embeddings
        distances, indices = self.query_window(index, embeddings, k, remove_self=True)
        
        # Collect pairs
        pairs = []
        n_queries = len(embeddings)
        
        for query_idx in range(n_queries):
            query_meta = metadata.iloc[query_idx]
            
            for neighbor_idx, similarity in zip(indices[query_idx], distances[query_idx]):
                # Skip invalid indices (from self-match removal)
                if neighbor_idx < 0 or neighbor_idx >= n_queries:
                    continue
                
                # Filter by threshold
                if similarity < threshold:
                    continue
                
                neighbor_meta = metadata.iloc[neighbor_idx]
                
                # Calculate time difference
                timestamp_1 = pd.to_datetime(query_meta['timestamp_utc'])
                timestamp_2 = pd.to_datetime(neighbor_meta['timestamp_utc'])
                time_diff = abs((timestamp_2 - timestamp_1).total_seconds() / 3600)  # hours
                
                # Create pair (will be deduplicated later)
                pair = {
                    'media_id_1': query_meta['media_id'],
                    'media_id_2': neighbor_meta['media_id'],
                    'similarity': float(similarity),
                    'user_id_1': query_meta['user_id'],
                    'user_id_2': neighbor_meta['user_id'],
                    'post_id_1': query_meta['post_id'],
                    'post_id_2': neighbor_meta['post_id'],
                    'timestamp_1': str(query_meta['timestamp_utc']),
                    'timestamp_2': str(neighbor_meta['timestamp_utc']),
                    'time_diff_hours': time_diff,
                }
                
                # Add image paths if available
                if 'image_path' in query_meta:
                    pair['image_path_1'] = query_meta['image_path']
                if 'image_path' in neighbor_meta:
                    pair['image_path_2'] = neighbor_meta['image_path']
                
                pairs.append(pair)
        
        if not pairs:
            return pd.DataFrame()
        
        pairs_df = pd.DataFrame(pairs)
        
        logger.info(
            f"Found {len(pairs_df)} pairs in window "
            f"(threshold={threshold}, k={k}, {n_queries} embeddings)"
        )
        
        return pairs_df


