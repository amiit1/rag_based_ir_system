"""
Dense Embedding Index Module for Hybrid RAG Information Retrieval System.

This module implements dense retrieval using FAISS (Facebook AI Similarity Search)
with sentence transformer embeddings.

Mathematical Background:
------------------------
Dense retrieval represents documents and queries as dense vectors in a 
continuous embedding space where semantic similarity is captured by vector proximity.

Embedding Model:
    The embedding model f(.) maps text to a d-dimensional vector:
    v = f(text) where v in R^d
    
    Models like BAAI/bge-small-en-v1.5 produce 384-dimensional embeddings.

Similarity Computation:
    For cosine similarity (normalized inner product):
    sim(q, d) = (q . d) / (||q|| * ||d||) = q_norm . d_norm
    
    For L2 distance:
    dist(q, d) = ||q - d||_2

FAISS Index Types:
    - IndexFlatIP: Exact inner product search (for normalized vectors = cosine)
    - IndexFlatL2: Exact L2 distance search
    - IndexIVFFlat: Approximate search with inverted file
    - IndexHNSWFlat: Approximate search with HNSW graphs

Author: RAG-IR System
"""

import os
import pickle
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass

import faiss

from chunker import Chunk


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class DenseSearchResult:
    """
    Result from dense embedding search.
    
    Attributes:
        chunk_id: ID of the matched chunk
        chunk_index: Index in the chunk list
        score: Similarity score (higher is more similar)
        text: Chunk text content
        distance: Raw FAISS distance (interpretation depends on index type)
    """
    chunk_id: str
    chunk_index: int
    score: float
    text: str
    distance: float = 0.0
    
    def __repr__(self) -> str:
        return f"DenseResult(chunk={self.chunk_id}, score={self.score:.4f})"


# =============================================================================
# Embedding Model Wrapper
# =============================================================================

class EmbeddingModel:
    """
    Wrapper for sentence transformer embedding models.
    
    This class handles:
    - Model loading with memory optimization
    - Batch embedding generation
    - Query vs document embedding (with optional prefixes)
    
    Parameters:
        model_name: HuggingFace model name or path
        device: Device to use ("cpu" or "cuda")
        max_length: Maximum sequence length
        batch_size: Batch size for embedding generation
    """
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 32
    ):
        self.logger = logging.getLogger("RAG-IR.EmbeddingModel")
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        
        self.model = None
        self.embedding_dim = None
        
        # BGE models use query prefix for retrieval
        self.use_query_prefix = "bge" in model_name.lower()
        self.query_prefix = "Represent this sentence for searching relevant passages: "
        
        self.logger.info(f"Initializing EmbeddingModel: {model_name} on {device}")
    
    def _load_model(self) -> None:
        """Lazy load the embedding model."""
        if self.model is not None:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            
            self.logger.info(f"Loading embedding model: {self.model_name}")
            
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
            
            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            self.logger.info(
                f"Model loaded: embedding_dim={self.embedding_dim}"
            )
            
        except ImportError:
            self.logger.error(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
            raise
    
    def encode(
        self,
        texts: Union[str, List[str]],
        is_query: bool = False,
        normalize: bool = True,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Encode texts into embedding vectors.
        
        Args:
            texts: Single text or list of texts to encode
            is_query: Whether these are queries (applies prefix for BGE)
            normalize: Whether to L2-normalize embeddings
            show_progress: Whether to show encoding progress bar
            
        Returns:
            NumPy array of shape (n_texts, embedding_dim)
        """
        self._load_model()
        
        # Handle single text
        if isinstance(texts, str):
            texts = [texts]
        
        # Apply query prefix for BGE models
        if is_query and self.use_query_prefix:
            texts = [self.query_prefix + t for t in texts]
        
        # Encode in batches
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings.astype(np.float32)
    
    def encode_documents(
        self,
        documents: List[str],
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Encode documents for indexing.
        
        Args:
            documents: List of document texts
            show_progress: Whether to show progress bar
            
        Returns:
            NumPy array of embeddings
        """
        return self.encode(
            documents,
            is_query=False,
            normalize=True,
            show_progress=show_progress
        )
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query for retrieval.
        
        Args:
            query: Query text
            
        Returns:
            NumPy array of shape (1, embedding_dim)
        """
        embedding = self.encode(
            query,
            is_query=True,
            normalize=True,
            show_progress=False
        )
        return embedding.reshape(1, -1)
    
    def get_embedding_dim(self) -> int:
        """Get the embedding dimension."""
        self._load_model()
        return self.embedding_dim


# =============================================================================
# Dense Index Implementation
# =============================================================================

class DenseIndex:
    """
    FAISS-based dense embedding index.
    
    This class provides:
    1. Building dense index from chunk embeddings
    2. Efficient similarity search
    3. Index persistence
    
    Parameters:
        embedding_model: EmbeddingModel instance or model name string
        index_type: FAISS index type ("Flat", "IVF", "HNSW")
        metric: Similarity metric ("cosine" or "l2")
        n_clusters: Number of clusters for IVF index
        device: Device for embedding model
    """
    
    def __init__(
        self,
        embedding_model: Union[str, EmbeddingModel] = "BAAI/bge-small-en-v1.5",
        index_type: str = "Flat",
        metric: str = "cosine",
        n_clusters: int = 100,
        device: str = "cpu"
    ):
        self.logger = logging.getLogger("RAG-IR.DenseIndex")
        
        # Initialize embedding model
        if isinstance(embedding_model, str):
            self.embedding_model = EmbeddingModel(
                model_name=embedding_model,
                device=device
            )
        else:
            self.embedding_model = embedding_model
        
        self.index_type = index_type
        self.metric = metric
        self.n_clusters = n_clusters
        
        # Index state
        self.index: Optional[faiss.Index] = None
        self.chunk_ids: List[str] = []
        self.chunk_texts: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.is_built = False
        
        self.logger.info(
            f"Initialized DenseIndex: index_type={index_type}, metric={metric}"
        )
    
    def _create_index(self, dim: int, n_vectors: int) -> faiss.Index:
        """
        Create FAISS index based on configuration.
        
        Args:
            dim: Embedding dimension
            n_vectors: Number of vectors to index
            
        Returns:
            FAISS index instance
        """
        if self.metric == "cosine":
            # Use inner product for normalized vectors (equivalent to cosine)
            if self.index_type == "Flat":
                index = faiss.IndexFlatIP(dim)
            elif self.index_type == "IVF":
                quantizer = faiss.IndexFlatIP(dim)
                n_clusters = min(self.n_clusters, n_vectors // 10)
                index = faiss.IndexIVFFlat(quantizer, dim, max(1, n_clusters))
            elif self.index_type == "HNSW":
                index = faiss.IndexHNSWFlat(dim, 32)  # M=32 connections
                index.hnsw.efConstruction = 200
            else:
                raise ValueError(f"Unknown index type: {self.index_type}")
        else:
            # L2 distance
            if self.index_type == "Flat":
                index = faiss.IndexFlatL2(dim)
            elif self.index_type == "IVF":
                quantizer = faiss.IndexFlatL2(dim)
                n_clusters = min(self.n_clusters, n_vectors // 10)
                index = faiss.IndexIVFFlat(quantizer, dim, max(1, n_clusters))
            elif self.index_type == "HNSW":
                index = faiss.IndexHNSWFlat(dim, 32)
            else:
                raise ValueError(f"Unknown index type: {self.index_type}")
        
        return index
    
    def build(
        self,
        chunks: List[Chunk],
        show_progress: bool = True
    ) -> None:
        """
        Build the dense index from chunks.
        
        This method:
        1. Extracts text from chunks
        2. Generates embeddings using the embedding model
        3. Creates and trains FAISS index
        4. Adds embeddings to the index
        
        Args:
            chunks: List of Chunk objects to index
            show_progress: Whether to show embedding progress
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list")
        
        self.logger.info(f"Building dense index from {len(chunks)} chunks...")
        
        # Extract texts and IDs
        self.chunk_texts = [chunk.text for chunk in chunks]
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        
        # Generate embeddings
        self.logger.info("Generating embeddings...")
        self.embeddings = self.embedding_model.encode_documents(
            self.chunk_texts,
            show_progress=show_progress
        )
        
        # Get dimensions
        n_vectors, dim = self.embeddings.shape
        
        # Create index
        self.index = self._create_index(dim, n_vectors)
        
        # Train index if needed (for IVF)
        if self.index_type == "IVF" and not self.index.is_trained:
            self.logger.info("Training IVF index...")
            self.index.train(self.embeddings)
        
        # Add vectors to index
        self.index.add(self.embeddings)
        
        self.is_built = True
        
        self.logger.info(
            f"Dense index built: {n_vectors} vectors, dim={dim}, "
            f"index_type={self.index_type}"
        )
    
    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> List[DenseSearchResult]:
        """
        Search the index for chunks similar to the query.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            
        Returns:
            List of DenseSearchResult objects sorted by score (descending)
        """
        if not self.is_built:
            raise RuntimeError("Index not built. Call build() first.")
        
        if not query or not query.strip():
            self.logger.warning("Empty query provided")
            return []
        
        # Encode query
        query_embedding = self.embedding_model.encode_query(query)
        
        # Search
        top_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Build results
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:  # Invalid index
                continue
            
            # Convert distance to similarity score
            if self.metric == "cosine":
                # For inner product with normalized vectors, score = distance
                score = float(dist)
            else:
                # For L2, convert distance to similarity
                score = 1.0 / (1.0 + float(dist))
            
            result = DenseSearchResult(
                chunk_id=self.chunk_ids[idx],
                chunk_index=int(idx),
                score=score,
                text=self.chunk_texts[idx],
                distance=float(dist)
            )
            results.append(result)
        
        self.logger.debug(f"Dense search returned {len(results)} results")
        
        return results
    
    def get_scores(self, query: str) -> np.ndarray:
        """
        Get raw similarity scores for all chunks.
        
        This method is useful for hybrid ranking where scores need
        to be combined with other retrieval methods.
        
        Args:
            query: Search query text
            
        Returns:
            NumPy array of similarity scores (one per chunk)
        """
        if not self.is_built:
            raise RuntimeError("Index not built. Call build() first.")
        
        if not query or not query.strip():
            return np.zeros(len(self.chunk_ids))
        
        # Encode query
        query_embedding = self.embedding_model.encode_query(query)
        
        # Compute similarities with all embeddings
        if self.metric == "cosine":
            # Dot product for normalized vectors
            scores = np.dot(self.embeddings, query_embedding.T).flatten()
        else:
            # L2 distance converted to similarity
            distances = np.linalg.norm(self.embeddings - query_embedding, axis=1)
            scores = 1.0 / (1.0 + distances)
        
        return scores
    
    def save(
        self,
        index_path: str,
        metadata_path: Optional[str] = None
    ) -> None:
        """
        Save the dense index to disk.
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata (chunk IDs, texts)
        """
        if not self.is_built:
            raise RuntimeError("Index not built. Call build() first.")
        
        # Create directories
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        if metadata_path is None:
            metadata_path = index_path.replace('.bin', '_metadata.pkl')
        
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'chunk_ids': self.chunk_ids,
                'chunk_texts': self.chunk_texts,
                'embeddings': self.embeddings,
                'config': {
                    'index_type': self.index_type,
                    'metric': self.metric,
                    'n_clusters': self.n_clusters,
                    'model_name': self.embedding_model.model_name
                }
            }, f)
        
        self.logger.info(f"Dense index saved to {index_path}")
    
    def load(
        self,
        index_path: str,
        metadata_path: Optional[str] = None
    ) -> None:
        """
        Load the dense index from disk.
        
        Args:
            index_path: Path to saved FAISS index
            metadata_path: Path to saved metadata
        """
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        if metadata_path is None:
            metadata_path = index_path.replace('.bin', '_metadata.pkl')
        
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.chunk_ids = data['chunk_ids']
            self.chunk_texts = data['chunk_texts']
            self.embeddings = data.get('embeddings')
            
            config = data.get('config', {})
            self.index_type = config.get('index_type', self.index_type)
            self.metric = config.get('metric', self.metric)
            self.n_clusters = config.get('n_clusters', self.n_clusters)
        
        self.is_built = True
        
        self.logger.info(
            f"Dense index loaded: {len(self.chunk_ids)} chunks"
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the index.
        
        Returns:
            Dictionary of index statistics
        """
        if not self.is_built:
            return {"status": "not_built"}
        
        return {
            "status": "built",
            "num_chunks": len(self.chunk_ids),
            "num_vectors": self.index.ntotal,
            "embedding_dim": self.embeddings.shape[1] if self.embeddings is not None else None,
            "index_type": self.index_type,
            "metric": self.metric,
            "model_name": self.embedding_model.model_name
        }
    
    def get_embedding(self, chunk_id: str) -> Optional[np.ndarray]:
        """
        Get the embedding for a specific chunk.
        
        Args:
            chunk_id: ID of the chunk
            
        Returns:
            Embedding vector or None if not found
        """
        if chunk_id not in self.chunk_ids:
            return None
        
        idx = self.chunk_ids.index(chunk_id)
        return self.embeddings[idx] if self.embeddings is not None else None


# =============================================================================
# Utility Functions
# =============================================================================

def create_dense_index_from_config(config: Any) -> DenseIndex:
    """
    Create a DenseIndex from a configuration object.
    
    Args:
        config: Configuration object with model and faiss settings
        
    Returns:
        Configured DenseIndex instance
    """
    embedding_model = EmbeddingModel(
        model_name=config.model.embedding_model_name,
        device=config.model.device,
        max_length=config.model.max_embedding_length,
        batch_size=config.model.embedding_batch_size
    )
    
    return DenseIndex(
        embedding_model=embedding_model,
        index_type=config.faiss.index_type,
        metric=config.faiss.metric,
        n_clusters=config.faiss.n_clusters
    )


def compute_embedding_similarity(
    embedding1: np.ndarray,
    embedding2: np.ndarray,
    metric: str = "cosine"
) -> float:
    """
    Compute similarity between two embeddings.
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
        metric: Similarity metric ("cosine" or "l2")
        
    Returns:
        Similarity score
    """
    if metric == "cosine":
        # Normalize and compute dot product
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))
    else:
        # L2 distance to similarity
        distance = np.linalg.norm(embedding1 - embedding2)
        return 1.0 / (1.0 + distance)


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Create test chunks
    from chunker import Chunk
    
    test_chunks = [
        Chunk(chunk_id="chunk_0", doc_id="doc_0", 
              text="Information retrieval is the process of finding relevant documents.",
              start_char=0, end_char=100, chunk_index=0),
        Chunk(chunk_id="chunk_1", doc_id="doc_0", 
              text="Machine learning algorithms can improve retrieval accuracy significantly.",
              start_char=100, end_char=200, chunk_index=1),
        Chunk(chunk_id="chunk_2", doc_id="doc_1", 
              text="Neural networks enable semantic understanding of natural language text.",
              start_char=0, end_char=100, chunk_index=0),
        Chunk(chunk_id="chunk_3", doc_id="doc_1", 
              text="TF-IDF is a classic term weighting scheme in information retrieval systems.",
              start_char=100, end_char=200, chunk_index=1),
        Chunk(chunk_id="chunk_4", doc_id="doc_2", 
              text="Dense retrieval uses embedding vectors for semantic similarity search.",
              start_char=0, end_char=100, chunk_index=0),
    ]
    
    print("Testing DenseIndex:")
    print("-" * 50)
    
    # Build index
    index = DenseIndex(
        embedding_model="BAAI/bge-small-en-v1.5",
        index_type="Flat",
        metric="cosine"
    )
    index.build(test_chunks)
    
    # Print statistics
    stats = index.get_statistics()
    print(f"\nIndex Statistics: {stats}")
    
    # Test search
    query = "How do neural networks help with text understanding?"
    print(f"\nSearching for: '{query}'")
    results = index.search(query, top_k=3)
    
    for result in results:
        print(f"  {result}")
        print(f"    Text: {result.text[:60]}...")
    
    # Test save/load
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        index_path = os.path.join(tmpdir, "faiss_index.bin")
        
        index.save(index_path)
        print(f"\nIndex saved to {tmpdir}")
        
        # Load into new index (need to create with same embedding model)
        new_index = DenseIndex(
            embedding_model="BAAI/bge-small-en-v1.5",
            index_type="Flat",
            metric="cosine"
        )
        new_index.load(index_path)
        print("Index loaded successfully")
        
        # Verify search works
        new_results = new_index.search(query, top_k=3)
        print(f"Loaded index search results: {len(new_results)} results")
