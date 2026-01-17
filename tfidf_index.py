"""
TF-IDF Index Module for Hybrid RAG Information Retrieval System.

This module implements the sparse retrieval component using Term Frequency-Inverse
Document Frequency (TF-IDF) weighting with scikit-learn.

Mathematical Background:
------------------------
TF-IDF is a numerical statistic that reflects the importance of a word in a 
document relative to a collection (corpus).

Term Frequency (TF):
    TF(t, d) = count(t in d) / total_terms(d)
    
    Or with sublinear scaling:
    TF(t, d) = 1 + log(count(t in d)) if count > 0, else 0

Inverse Document Frequency (IDF):
    IDF(t) = log(N / df(t)) + 1
    
    Where:
    - N = total number of documents
    - df(t) = number of documents containing term t

TF-IDF Score:
    TF-IDF(t, d) = TF(t, d) * IDF(t)

For retrieval, we compute cosine similarity between query and document vectors:
    sim(q, d) = (q . d) / (||q|| * ||d||)

Author: RAG-IR System
"""

import os
import pickle
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix, save_npz, load_npz

from chunker import Chunk


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class TFIDFSearchResult:
    """
    Result from TF-IDF search.
    
    Attributes:
        chunk_id: ID of the matched chunk
        chunk_index: Index in the chunk list
        score: TF-IDF cosine similarity score
        text: Chunk text content
    """
    chunk_id: str
    chunk_index: int
    score: float
    text: str
    
    def __repr__(self) -> str:
        return f"TFIDFResult(chunk={self.chunk_id}, score={self.score:.4f})"


# =============================================================================
# TF-IDF Index Implementation
# =============================================================================

class TFIDFIndex:
    """
    TF-IDF sparse index for text retrieval.
    
    This class provides functionality to:
    1. Build a TF-IDF matrix from text chunks
    2. Persist and load the index
    3. Search for similar chunks given a query
    
    The implementation uses scikit-learn's TfidfVectorizer with configurable
    parameters for flexibility in different use cases.
    
    Parameters:
        max_features: Maximum vocabulary size (default: 10000)
        ngram_range: Range of n-grams to include (default: (1, 2))
        min_df: Minimum document frequency (default: 1)
        max_df: Maximum document frequency as proportion (default: 0.95)
        sublinear_tf: Use sublinear TF scaling (default: True)
        stop_words: Stop words list (default: "english")
    
    Usage:
        index = TFIDFIndex()
        index.build(chunks)
        results = index.search("query text", top_k=5)
    """
    
    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
        stop_words: Optional[str] = "english"
    ):
        """Initialize the TF-IDF index with configuration parameters."""
        self.logger = logging.getLogger("RAG-IR.TFIDFIndex")
        
        # Configuration
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.stop_words = stop_words
        
        # Initialize vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            stop_words=stop_words,
            lowercase=True,
            strip_accents='unicode',
            norm='l2'  # L2 normalization for cosine similarity
        )
        
        # Index state
        self.tfidf_matrix: Optional[csr_matrix] = None
        self.chunk_ids: List[str] = []
        self.chunk_texts: List[str] = []
        self.is_built = False
        
        self.logger.info(
            f"Initialized TFIDFIndex: max_features={max_features}, "
            f"ngram_range={ngram_range}, sublinear_tf={sublinear_tf}"
        )
    
    def build(self, chunks: List[Chunk]) -> None:
        """
        Build the TF-IDF index from chunks.
        
        This method:
        1. Extracts text from all chunks
        2. Fits the TF-IDF vectorizer
        3. Transforms texts to TF-IDF vectors
        4. Stores chunk IDs for result mapping
        
        Args:
            chunks: List of Chunk objects to index
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list")
        
        self.logger.info(f"Building TF-IDF index from {len(chunks)} chunks...")
        
        # Extract texts and IDs
        self.chunk_texts = [chunk.text for chunk in chunks]
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        
        # Build TF-IDF matrix
        self.tfidf_matrix = self.vectorizer.fit_transform(self.chunk_texts)
        
        self.is_built = True
        
        # Log statistics
        vocab_size = len(self.vectorizer.vocabulary_)
        matrix_shape = self.tfidf_matrix.shape
        sparsity = 1.0 - (self.tfidf_matrix.nnz / (matrix_shape[0] * matrix_shape[1]))
        
        self.logger.info(
            f"TF-IDF index built: vocabulary_size={vocab_size}, "
            f"matrix_shape={matrix_shape}, sparsity={sparsity:.4f}"
        )
    
    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> List[TFIDFSearchResult]:
        """
        Search the index for chunks similar to the query.
        
        The search process:
        1. Transform query to TF-IDF vector using fitted vectorizer
        2. Compute cosine similarity with all indexed chunks
        3. Rank by similarity score
        4. Return top-k results
        
        Args:
            query: Search query text
            top_k: Number of results to return
            
        Returns:
            List of TFIDFSearchResult objects sorted by score (descending)
        """
        if not self.is_built:
            raise RuntimeError("Index not built. Call build() first.")
        
        if not query or not query.strip():
            self.logger.warning("Empty query provided")
            return []
        
        # Transform query to TF-IDF vector
        query_vector = self.vectorizer.transform([query])
        
        # Compute cosine similarities
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get top-k indices
        top_k = min(top_k, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include non-zero scores
                result = TFIDFSearchResult(
                    chunk_id=self.chunk_ids[idx],
                    chunk_index=idx,
                    score=float(similarities[idx]),
                    text=self.chunk_texts[idx]
                )
                results.append(result)
        
        self.logger.debug(f"TF-IDF search returned {len(results)} results")
        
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
        
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        return similarities
    
    def save(
        self,
        vectorizer_path: str,
        matrix_path: str
    ) -> None:
        """
        Save the TF-IDF index to disk.
        
        Args:
            vectorizer_path: Path to save the vectorizer (pickle)
            matrix_path: Path to save the TF-IDF matrix (pickle)
        """
        if not self.is_built:
            raise RuntimeError("Index not built. Call build() first.")
        
        # Create directories if needed
        os.makedirs(os.path.dirname(vectorizer_path), exist_ok=True)
        os.makedirs(os.path.dirname(matrix_path), exist_ok=True)
        
        # Save vectorizer
        with open(vectorizer_path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'chunk_ids': self.chunk_ids,
                'chunk_texts': self.chunk_texts,
                'config': {
                    'max_features': self.max_features,
                    'ngram_range': self.ngram_range,
                    'min_df': self.min_df,
                    'max_df': self.max_df,
                    'sublinear_tf': self.sublinear_tf,
                    'stop_words': self.stop_words
                }
            }, f)
        
        # Save matrix
        with open(matrix_path, 'wb') as f:
            pickle.dump(self.tfidf_matrix, f)
        
        self.logger.info(f"TF-IDF index saved to {vectorizer_path} and {matrix_path}")
    
    def load(
        self,
        vectorizer_path: str,
        matrix_path: str
    ) -> None:
        """
        Load the TF-IDF index from disk.
        
        Args:
            vectorizer_path: Path to the saved vectorizer
            matrix_path: Path to the saved TF-IDF matrix
        """
        # Load vectorizer and metadata
        with open(vectorizer_path, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.chunk_ids = data['chunk_ids']
            self.chunk_texts = data['chunk_texts']
            
            # Restore config
            config = data.get('config', {})
            self.max_features = config.get('max_features', self.max_features)
            self.ngram_range = config.get('ngram_range', self.ngram_range)
            self.min_df = config.get('min_df', self.min_df)
            self.max_df = config.get('max_df', self.max_df)
            self.sublinear_tf = config.get('sublinear_tf', self.sublinear_tf)
            self.stop_words = config.get('stop_words', self.stop_words)
        
        # Load matrix
        with open(matrix_path, 'rb') as f:
            self.tfidf_matrix = pickle.load(f)
        
        self.is_built = True
        
        self.logger.info(
            f"TF-IDF index loaded: {len(self.chunk_ids)} chunks, "
            f"vocabulary_size={len(self.vectorizer.vocabulary_)}"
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
            "vocabulary_size": len(self.vectorizer.vocabulary_),
            "matrix_shape": self.tfidf_matrix.shape,
            "matrix_nnz": self.tfidf_matrix.nnz,
            "sparsity": 1.0 - (self.tfidf_matrix.nnz / 
                             (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])),
            "max_features": self.max_features,
            "ngram_range": self.ngram_range
        }
    
    def get_top_terms(self, n: int = 20) -> List[Tuple[str, float]]:
        """
        Get the top terms by IDF score.
        
        Args:
            n: Number of top terms to return
            
        Returns:
            List of (term, idf_score) tuples
        """
        if not self.is_built:
            return []
        
        feature_names = self.vectorizer.get_feature_names_out()
        idf_scores = self.vectorizer.idf_
        
        # Sort by IDF score (descending)
        top_indices = np.argsort(idf_scores)[::-1][:n]
        
        return [(feature_names[i], idf_scores[i]) for i in top_indices]
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze a query and return its TF-IDF representation.
        
        Useful for debugging and understanding retrieval behavior.
        
        Args:
            query: Query text to analyze
            
        Returns:
            Dictionary with query analysis
        """
        if not self.is_built:
            return {"error": "Index not built"}
        
        query_vector = self.vectorizer.transform([query])
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get non-zero features
        non_zero_indices = query_vector.nonzero()[1]
        query_terms = []
        
        for idx in non_zero_indices:
            query_terms.append({
                "term": feature_names[idx],
                "tfidf_score": float(query_vector[0, idx])
            })
        
        # Sort by score
        query_terms.sort(key=lambda x: x["tfidf_score"], reverse=True)
        
        return {
            "query": query,
            "num_terms": len(query_terms),
            "terms": query_terms[:20]  # Top 20
        }


# =============================================================================
# Utility Functions
# =============================================================================

def create_tfidf_index_from_config(config: Any) -> TFIDFIndex:
    """
    Create a TFIDFIndex from a configuration object.
    
    Args:
        config: Configuration object with tfidf settings
        
    Returns:
        Configured TFIDFIndex instance
    """
    return TFIDFIndex(
        max_features=config.tfidf.max_features,
        ngram_range=config.tfidf.ngram_range,
        min_df=config.tfidf.min_df,
        max_df=config.tfidf.max_df,
        sublinear_tf=config.tfidf.sublinear_tf,
        stop_words=config.tfidf.stop_words
    )


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Create test chunks
    from chunker import Chunk
    
    test_chunks = [
        Chunk(chunk_id="chunk_0", doc_id="doc_0", text="Information retrieval is the process of finding relevant documents.", 
              start_char=0, end_char=100, chunk_index=0),
        Chunk(chunk_id="chunk_1", doc_id="doc_0", text="Machine learning algorithms can improve retrieval accuracy.",
              start_char=100, end_char=200, chunk_index=1),
        Chunk(chunk_id="chunk_2", doc_id="doc_1", text="Neural networks enable semantic understanding of text.",
              start_char=0, end_char=100, chunk_index=0),
        Chunk(chunk_id="chunk_3", doc_id="doc_1", text="TF-IDF is a classic weighting scheme in information retrieval.",
              start_char=100, end_char=200, chunk_index=1),
        Chunk(chunk_id="chunk_4", doc_id="doc_2", text="Dense retrieval uses embedding vectors for similarity search.",
              start_char=0, end_char=100, chunk_index=0),
    ]
    
    print("Testing TFIDFIndex:")
    print("-" * 50)
    
    # Build index
    index = TFIDFIndex(max_features=1000, ngram_range=(1, 2))
    index.build(test_chunks)
    
    # Print statistics
    stats = index.get_statistics()
    print(f"\nIndex Statistics: {stats}")
    
    # Test search
    query = "information retrieval algorithms"
    print(f"\nSearching for: '{query}'")
    results = index.search(query, top_k=3)
    
    for result in results:
        print(f"  {result}")
    
    # Analyze query
    analysis = index.analyze_query(query)
    print(f"\nQuery Analysis: {analysis}")
    
    # Test save/load
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        vec_path = os.path.join(tmpdir, "vectorizer.pkl")
        mat_path = os.path.join(tmpdir, "matrix.pkl")
        
        index.save(vec_path, mat_path)
        print(f"\nIndex saved to {tmpdir}")
        
        # Load into new index
        new_index = TFIDFIndex()
        new_index.load(vec_path, mat_path)
        print("Index loaded successfully")
        
        # Verify search works
        new_results = new_index.search(query, top_k=3)
        print(f"Loaded index search results: {len(new_results)} results")
