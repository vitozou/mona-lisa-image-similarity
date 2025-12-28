"""
Evaluation module for comparing ANN methods.

Provides metrics for comparing approximate ANN methods (IVF, HNSW) against
FlatIP (exact, treated as oracle) for ablation studies.
"""

import time
import numpy as np
import faiss
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class ANNEvaluator:
    """
    Evaluates approximate ANN methods against exact FlatIP.
    
    Measures recall@k, QPS, latency, build time, and memory usage.
    """
    
    def __init__(self):
        """Initialize evaluator."""
        pass
    
    def evaluate_recall_at_k(
        self,
        approximate_index: faiss.Index,
        exact_index: faiss.Index,
        query_embeddings: np.ndarray,
        k: int
    ) -> float:
        """
        Compute recall@k: fraction of exact top-k neighbors found by approximate method.
        
        Args:
            approximate_index: Approximate ANN index (e.g., IVF, HNSW)
            exact_index: Exact FlatIP index (oracle)
            query_embeddings: Query embeddings, shape (N, embedding_dim)
            k: Number of neighbors to compare
            
        Returns:
            Recall@k score (0.0 to 1.0)
        """
        # Ensure float32 and contiguous
        query_embeddings = np.ascontiguousarray(query_embeddings.astype(np.float32))
        
        # Query both indexes
        exact_distances, exact_indices = exact_index.search(query_embeddings, k)
        approx_distances, approx_indices = approximate_index.search(query_embeddings, k)
        
        # Compute recall: for each query, how many of exact top-k are in approximate top-k
        total_recall = 0.0
        n_queries = len(query_embeddings)
        
        for i in range(n_queries):
            exact_set = set(exact_indices[i])
            approx_set = set(approx_indices[i])
            intersection = len(exact_set & approx_set)
            recall = intersection / k if k > 0 else 0.0
            total_recall += recall
        
        return total_recall / n_queries if n_queries > 0 else 0.0
    
    def measure_qps(
        self,
        index: faiss.Index,
        query_embeddings: np.ndarray,
        k: int,
        num_queries: int = 1000,
        warmup: int = 100
    ) -> float:
        """
        Measure queries per second (QPS).
        
        Args:
            index: FAISS index to test
            query_embeddings: Query embeddings, shape (N, embedding_dim)
            k: Number of neighbors to retrieve
            num_queries: Number of queries to run for measurement
            warmup: Number of warmup queries (excluded from timing)
            
        Returns:
            Queries per second
        """
        query_embeddings = np.ascontiguousarray(query_embeddings.astype(np.float32))
        
        # Warmup
        if len(query_embeddings) > warmup:
            warmup_queries = query_embeddings[:warmup]
            index.search(warmup_queries, k)
        
        # Actual measurement
        test_queries = query_embeddings[:num_queries] if len(query_embeddings) >= num_queries else query_embeddings
        
        start_time = time.time()
        index.search(test_queries, k)
        elapsed = time.time() - start_time
        
        qps = len(test_queries) / elapsed if elapsed > 0 else 0.0
        return qps
    
    def measure_latency(
        self,
        index: faiss.Index,
        query_embeddings: np.ndarray,
        k: int,
        num_queries: int = 1000
    ) -> Dict[str, float]:
        """
        Measure query latency statistics.
        
        Args:
            index: FAISS index to test
            query_embeddings: Query embeddings
            k: Number of neighbors to retrieve
            num_queries: Number of queries to measure
            
        Returns:
            Dictionary with 'mean', 'median', 'p95', 'p99' latency in seconds
        """
        query_embeddings = np.ascontiguousarray(query_embeddings.astype(np.float32))
        test_queries = query_embeddings[:num_queries] if len(query_embeddings) >= num_queries else query_embeddings
        
        latencies = []
        for query in test_queries:
            start = time.time()
            index.search(query.reshape(1, -1), k)
            latencies.append(time.time() - start)
        
        latencies = np.array(latencies)
        
        return {
            'mean': float(np.mean(latencies)),
            'median': float(np.median(latencies)),
            'p95': float(np.percentile(latencies, 95)),
            'p99': float(np.percentile(latencies, 99)),
            'min': float(np.min(latencies)),
            'max': float(np.max(latencies))
        }
    
    def measure_build_time(
        self,
        embeddings: np.ndarray,
        index_factory: str
    ) -> float:
        """
        Measure index construction time.
        
        Args:
            embeddings: Embeddings to index, shape (N, embedding_dim)
            index_factory: FAISS index factory string (e.g., "Flat", "IVF100,Flat")
            
        Returns:
            Build time in seconds
        """
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        embedding_dim = embeddings.shape[1]
        
        start_time = time.time()
        index = faiss.index_factory(embedding_dim, index_factory)
        
        # Train if needed (for IVF, etc.)
        if index.is_trained:
            index.train(embeddings)
        
        index.add(embeddings)
        elapsed = time.time() - start_time
        
        return elapsed
    
    def measure_memory_usage(self, index: faiss.Index) -> Dict[str, float]:
        """
        Measure index memory usage.
        
        Args:
            index: FAISS index
            
        Returns:
            Dictionary with memory usage in bytes:
            - 'ram_bytes': Approximate RAM usage
            - 'ntotal': Number of vectors in index
            - 'd': Vector dimension
        """
        # FAISS doesn't provide direct memory measurement, but we can estimate
        ntotal = index.ntotal
        d = index.d
        
        # Rough estimate: each vector is d * 4 bytes (float32)
        # Plus index overhead (varies by index type)
        base_memory = ntotal * d * 4  # Base vector storage
        
        # Index-specific overhead (rough estimates)
        if isinstance(index, faiss.IndexFlat):
            overhead = 0  # Minimal overhead
        elif isinstance(index, faiss.IndexIVF):
            # IVF has codebook + inverted lists
            overhead = base_memory * 0.1  # Rough estimate
        else:
            overhead = base_memory * 0.2  # Conservative estimate for other types
        
        return {
            'ram_bytes': base_memory + overhead,
            'ntotal': ntotal,
            'd': d,
            'estimated_overhead_bytes': overhead
        }
    
    def compare_methods(
        self,
        embeddings: np.ndarray,
        query_embeddings: np.ndarray,
        exact_index: faiss.Index,
        approximate_index: faiss.Index,
        k: int = 50
    ) -> Dict[str, float]:
        """
        Comprehensive comparison of approximate vs exact method.
        
        Args:
            embeddings: All embeddings (for context)
            query_embeddings: Query embeddings
            exact_index: Exact FlatIP index
            approximate_index: Approximate index (IVF, HNSW, etc.)
            k: Number of neighbors
            
        Returns:
            Dictionary with all metrics
        """
        results = {}
        
        # Recall@k
        recall = self.evaluate_recall_at_k(approximate_index, exact_index, query_embeddings, k)
        results['recall_at_k'] = recall
        
        # QPS
        exact_qps = self.measure_qps(exact_index, query_embeddings, k)
        approx_qps = self.measure_qps(approximate_index, query_embeddings, k)
        results['exact_qps'] = exact_qps
        results['approx_qps'] = approx_qps
        results['speedup'] = approx_qps / exact_qps if exact_qps > 0 else 0.0
        
        # Memory
        exact_memory = self.measure_memory_usage(exact_index)
        approx_memory = self.measure_memory_usage(approximate_index)
        results['exact_memory_mb'] = exact_memory['ram_bytes'] / (1024 * 1024)
        results['approx_memory_mb'] = approx_memory['ram_bytes'] / (1024 * 1024)
        
        return results


