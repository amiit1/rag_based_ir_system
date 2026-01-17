"""
Retriever Module for Hybrid RAG Information Retrieval System.

This module provides a unified interface for hybrid retrieval, combining
TF-IDF sparse retrieval with dense embedding-based retrieval.

The retriever handles:
1. Index management (building, loading, saving)
2. Query processing
3. Hybrid search with configurable fusion
4. Metadata management for chunks

Author: RAG-IR System
"""

import os
import pickle
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass

import numpy as np

from config import Config, default_config
from data_loader import Document, DocumentLoader
from chunker import Chunk, DocumentChunker
from tfidf_index import TFIDFIndex
from dense_index import DenseIndex, EmbeddingModel
from hybrid_ranker import HybridRanker, HybridSearchResult


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class RetrievalResult:
    """
    Complete result from hybrid retrieval.
    
    Attributes:
        query: The search query
        results: List of ranked HybridSearchResult objects
        num_chunks: Total number of indexed chunks
        alpha: Alpha value used for fusion
        metadata: Additional retrieval metadata
    """
    query: str
    results: List[HybridSearchResult]
    num_chunks: int
    alpha: float
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def get_top_texts(self, n: int = 5) -> List[str]:
        """Get the text of the top n results."""
        return [r.text for r in self.results[:n]]
    
    def get_context_string(self, n: int = 5, separator: str = "\n\n---\n\n") -> str:
        """Get concatenated context from top n results."""
        texts = self.get_top_texts(n)
        return separator.join(texts)


# =============================================================================
# Hybrid Retriever Implementation
# =============================================================================

class HybridRetriever:
    """
    Unified hybrid retriever combining TF-IDF and dense retrieval.
    
    This class provides a complete retrieval pipeline:
    1. Document loading and chunking
    2. Index building (TF-IDF and dense)
    3. Hybrid search with score fusion
    4. Index persistence
    
    Parameters:
        config: Configuration object (uses default if not provided)
        
    Usage:
        retriever = HybridRetriever()
        retriever.index_documents(documents)
        results = retriever.search("query", top_k=5)
    """
    
    def __init__(self, config: Optional[Config] = None):
        """Initialize the hybrid retriever."""
        self.config = config or default_config
        self.logger = logging.getLogger("RAG-IR.HybridRetriever")
        
        # Initialize components
        self.document_loader = DocumentLoader()
        self.chunker = DocumentChunker(
            chunk_size=self.config.chunk.chunk_size,
            chunk_overlap=self.config.chunk.chunk_overlap,
            min_chunk_size=self.config.chunk.min_chunk_size,
            tokenizer_type=self.config.chunk.tokenizer_type
        )
        
        # Initialize indexes
        self.tfidf_index = TFIDFIndex(
            max_features=self.config.tfidf.max_features,
            ngram_range=self.config.tfidf.ngram_range,
            min_df=self.config.tfidf.min_df,
            max_df=self.config.tfidf.max_df,
            sublinear_tf=self.config.tfidf.sublinear_tf,
            stop_words=self.config.tfidf.stop_words
        )
        
        self.embedding_model = EmbeddingModel(
            model_name=self.config.model.embedding_model_name,
            device=self.config.model.device,
            max_length=self.config.model.max_embedding_length,
            batch_size=self.config.model.embedding_batch_size
        )
        
        self.dense_index = DenseIndex(
            embedding_model=self.embedding_model,
            index_type=self.config.faiss.index_type,
            metric=self.config.faiss.metric,
            n_clusters=self.config.faiss.n_clusters
        )
        
        # Initialize ranker
        self.ranker = HybridRanker(
            alpha=self.config.retrieval.alpha,
            normalization=self.config.retrieval.normalization_method,
            min_score_threshold=self.config.retrieval.min_score_threshold
        )
        
        # State
        self.chunks: List[Chunk] = []
        self.documents: List[Document] = []
        self.is_indexed = False
        
        self.logger.info("HybridRetriever initialized")
    
    # =========================================================================
    # Document and Chunk Management
    # =========================================================================
    
    def load_documents(self, path: str, recursive: bool = False) -> List[Document]:
        """
        Load documents from a file or directory.
        
        Args:
            path: Path to file or directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of loaded Document objects
        """
        if os.path.isfile(path):
            documents = [self.document_loader.load_file(path)]
        elif os.path.isdir(path):
            documents = self.document_loader.load_directory(path, recursive)
        else:
            raise FileNotFoundError(f"Path not found: {path}")
        
        self.documents.extend(documents)
        self.logger.info(f"Loaded {len(documents)} documents from {path}")
        
        return documents
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the collection.
        
        Args:
            documents: List of Document objects to add
        """
        self.documents.extend(documents)
        self.logger.info(f"Added {len(documents)} documents")
    
    def clear_documents(self) -> None:
        """Clear all loaded documents and chunks."""
        self.documents = []
        self.chunks = []
        self.is_indexed = False
        self.logger.info("Cleared all documents and chunks")
    
    # =========================================================================
    # Indexing
    # =========================================================================
    
    def index_documents(
        self,
        documents: Optional[List[Document]] = None,
        show_progress: bool = True
    ) -> None:
        """
        Index documents for retrieval.
        
        This method:
        1. Chunks all documents
        2. Builds TF-IDF index
        3. Builds dense embedding index
        
        Args:
            documents: Documents to index (uses loaded documents if not provided)
            show_progress: Whether to show progress for embedding generation
        """
        if documents is not None:
            self.documents = documents
        
        if not self.documents:
            raise ValueError("No documents to index. Load documents first.")
        
        self.logger.info(f"Indexing {len(self.documents)} documents...")
        
        # Chunk documents
        self.chunks = self.chunker.chunk_documents(self.documents)
        
        if not self.chunks:
            raise ValueError("No chunks generated from documents")
        
        self.logger.info(f"Generated {len(self.chunks)} chunks")
        
        # Build TF-IDF index
        self.logger.info("Building TF-IDF index...")
        self.tfidf_index.build(self.chunks)
        
        # Build dense index
        self.logger.info("Building dense index...")
        self.dense_index.build(self.chunks, show_progress=show_progress)
        
        self.is_indexed = True
        self.logger.info("Indexing complete")
    
    def index_chunks(
        self,
        chunks: List[Chunk],
        show_progress: bool = True
    ) -> None:
        """
        Index pre-chunked content directly.
        
        Args:
            chunks: List of Chunk objects to index
            show_progress: Whether to show progress
        """
        if not chunks:
            raise ValueError("No chunks provided")
        
        self.chunks = chunks
        
        # Build indexes
        self.tfidf_index.build(self.chunks)
        self.dense_index.build(self.chunks, show_progress=show_progress)
        
        self.is_indexed = True
        self.logger.info(f"Indexed {len(chunks)} chunks")
    
    # =========================================================================
    # Search
    # =========================================================================
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None
    ) -> RetrievalResult:
        """
        Perform hybrid search.
        
        Args:
            query: Search query text
            top_k: Number of results to return (uses config default if not provided)
            alpha: Fusion weight (uses config default if not provided)
            
        Returns:
            RetrievalResult with ranked chunks
        """
        if not self.is_indexed:
            raise RuntimeError("Index not built. Call index_documents() first.")
        
        if not query or not query.strip():
            return RetrievalResult(
                query=query,
                results=[],
                num_chunks=len(self.chunks),
                alpha=self.config.retrieval.alpha
            )
        
        top_k = top_k or self.config.retrieval.top_k
        
        # Update alpha if provided
        if alpha is not None:
            self.ranker.update_alpha(alpha)
        
        # Get scores from both indexes
        tfidf_scores = self.tfidf_index.get_scores(query)
        dense_scores = self.dense_index.get_scores(query)
        
        # Get chunk metadata
        chunk_metadata = [
            {
                "doc_id": chunk.doc_id,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                **chunk.metadata
            }
            for chunk in self.chunks
        ]
        
        # Perform hybrid ranking
        results = self.ranker.rank(
            dense_scores=dense_scores,
            tfidf_scores=tfidf_scores,
            chunk_ids=[c.chunk_id for c in self.chunks],
            chunk_texts=[c.text for c in self.chunks],
            top_k=top_k,
            metadata=chunk_metadata
        )
        
        return RetrievalResult(
            query=query,
            results=results,
            num_chunks=len(self.chunks),
            alpha=self.ranker.alpha,
            metadata={
                "tfidf_stats": {
                    "max": float(np.max(tfidf_scores)),
                    "mean": float(np.mean(tfidf_scores))
                },
                "dense_stats": {
                    "max": float(np.max(dense_scores)),
                    "mean": float(np.mean(dense_scores))
                }
            }
        )
    
    def search_tfidf_only(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> List[HybridSearchResult]:
        """
        Perform TF-IDF only search (alpha = 0).
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of search results
        """
        return self.search(query, top_k, alpha=0.0).results
    
    def search_dense_only(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> List[HybridSearchResult]:
        """
        Perform dense retrieval only (alpha = 1).
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of search results
        """
        return self.search(query, top_k, alpha=1.0).results
    
    # =========================================================================
    # Persistence
    # =========================================================================
    
    def save_index(self, index_dir: Optional[str] = None) -> None:
        """
        Save all indexes to disk.
        
        Args:
            index_dir: Directory to save indexes (uses config default if not provided)
        """
        if not self.is_indexed:
            raise RuntimeError("No index to save. Build index first.")
        
        index_dir = index_dir or self.config.paths.index_dir
        os.makedirs(index_dir, exist_ok=True)
        
        # Save TF-IDF index
        tfidf_vec_path = os.path.join(index_dir, "tfidf_vectorizer.pkl")
        tfidf_mat_path = os.path.join(index_dir, "tfidf_matrix.pkl")
        self.tfidf_index.save(tfidf_vec_path, tfidf_mat_path)
        
        # Save dense index
        dense_index_path = os.path.join(index_dir, "faiss_index.bin")
        self.dense_index.save(dense_index_path)
        
        # Save chunks metadata
        chunks_path = os.path.join(index_dir, "chunks_metadata.pkl")
        with open(chunks_path, 'wb') as f:
            pickle.dump({
                'chunks': self.chunks,
                'documents': [
                    {
                        'doc_id': d.doc_id,
                        'filename': d.filename,
                        'filepath': d.filepath,
                        'file_type': d.file_type,
                        'num_pages': d.num_pages
                    }
                    for d in self.documents
                ]
            }, f)
        
        self.logger.info(f"Index saved to {index_dir}")
    
    def load_index(self, index_dir: Optional[str] = None) -> None:
        """
        Load indexes from disk.
        
        Args:
            index_dir: Directory to load indexes from
        """
        index_dir = index_dir or self.config.paths.index_dir
        
        # Load TF-IDF index
        tfidf_vec_path = os.path.join(index_dir, "tfidf_vectorizer.pkl")
        tfidf_mat_path = os.path.join(index_dir, "tfidf_matrix.pkl")
        self.tfidf_index.load(tfidf_vec_path, tfidf_mat_path)
        
        # Load dense index
        dense_index_path = os.path.join(index_dir, "faiss_index.bin")
        self.dense_index.load(dense_index_path)
        
        # Load chunks metadata
        chunks_path = os.path.join(index_dir, "chunks_metadata.pkl")
        with open(chunks_path, 'rb') as f:
            data = pickle.load(f)
            self.chunks = data['chunks']
        
        self.is_indexed = True
        self.logger.info(f"Index loaded from {index_dir}")
    
    def index_exists(self, index_dir: Optional[str] = None) -> bool:
        """
        Check if saved index exists.
        
        Args:
            index_dir: Directory to check
            
        Returns:
            True if all index files exist
        """
        index_dir = index_dir or self.config.paths.index_dir
        
        required_files = [
            "tfidf_vectorizer.pkl",
            "tfidf_matrix.pkl",
            "faiss_index.bin",
            "chunks_metadata.pkl"
        ]
        
        return all(
            os.path.exists(os.path.join(index_dir, f))
            for f in required_files
        )
    
    # =========================================================================
    # Statistics and Information
    # =========================================================================
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get retriever statistics.
        
        Returns:
            Dictionary of statistics
        """
        stats = {
            "is_indexed": self.is_indexed,
            "num_documents": len(self.documents),
            "num_chunks": len(self.chunks),
            "config": {
                "chunk_size": self.config.chunk.chunk_size,
                "chunk_overlap": self.config.chunk.chunk_overlap,
                "alpha": self.config.retrieval.alpha,
                "top_k": self.config.retrieval.top_k
            }
        }
        
        if self.is_indexed:
            stats["tfidf_index"] = self.tfidf_index.get_statistics()
            stats["dense_index"] = self.dense_index.get_statistics()
        
        return stats
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """
        Get a chunk by its ID.
        
        Args:
            chunk_id: ID of the chunk
            
        Returns:
            Chunk object or None if not found
        """
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
    
    def get_chunks_by_document(self, doc_id: str) -> List[Chunk]:
        """
        Get all chunks from a specific document.
        
        Args:
            doc_id: Document ID
            
        Returns:
            List of chunks from the document
        """
        return [c for c in self.chunks if c.doc_id == doc_id]
    
    def update_alpha(self, alpha: float) -> None:
        """
        Update the fusion alpha parameter.
        
        Args:
            alpha: New alpha value in [0, 1]
        """
        self.ranker.update_alpha(alpha)
        self.config.retrieval.alpha = alpha


# =============================================================================
# Convenience Functions
# =============================================================================

def create_retriever(
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    alpha: float = 0.5,
    top_k: int = 5
) -> HybridRetriever:
    """
    Create a hybrid retriever with custom settings.
    
    Args:
        embedding_model: Name of embedding model
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        alpha: Fusion weight for dense scores
        top_k: Default number of results
        
    Returns:
        Configured HybridRetriever instance
    """
    config = Config()
    config.model.embedding_model_name = embedding_model
    config.chunk.chunk_size = chunk_size
    config.chunk.chunk_overlap = chunk_overlap
    config.retrieval.alpha = alpha
    config.retrieval.top_k = top_k
    
    return HybridRetriever(config)


def quick_search(
    query: str,
    documents_path: str,
    top_k: int = 5,
    alpha: float = 0.5
) -> RetrievalResult:
    """
    Quick one-shot search without explicit setup.
    
    Args:
        query: Search query
        documents_path: Path to documents
        top_k: Number of results
        alpha: Fusion weight
        
    Returns:
        RetrievalResult
    """
    retriever = HybridRetriever()
    retriever.load_documents(documents_path)
    retriever.index_documents()
    return retriever.search(query, top_k=top_k, alpha=alpha)


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    import sys
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing HybridRetriever:")
    print("-" * 50)
    
    # Create test documents
    from data_loader import Document
    
    test_docs = [
        Document(
            doc_id="doc_0",
            filename="ir_intro.txt",
            filepath="/test/ir_intro.txt",
            content="""
            Information retrieval (IR) is the process of obtaining relevant information 
            from a large repository. The primary goal is to find documents that match 
            the user's information need. Modern IR systems use various techniques including 
            keyword matching, vector space models, and neural approaches.
            """,
            file_type="txt"
        ),
        Document(
            doc_id="doc_1",
            filename="neural_ir.txt",
            filepath="/test/neural_ir.txt",
            content="""
            Neural information retrieval has gained significant attention in recent years.
            Dense retrieval methods use neural networks to create dense vector representations
            of documents and queries. These representations capture semantic meaning beyond
            simple keyword matching. BERT-based models have shown impressive results.
            """,
            file_type="txt"
        ),
        Document(
            doc_id="doc_2",
            filename="tfidf.txt",
            filepath="/test/tfidf.txt",
            content="""
            TF-IDF (Term Frequency-Inverse Document Frequency) is a classic weighting scheme
            in information retrieval. It considers both how often a term appears in a document
            and how rare it is across the collection. Despite being simple, TF-IDF remains
            effective for many retrieval tasks.
            """,
            file_type="txt"
        ),
    ]
    
    # Create retriever
    retriever = create_retriever(
        chunk_size=100,
        chunk_overlap=20,
        alpha=0.5,
        top_k=3
    )
    
    # Index documents
    retriever.index_documents(test_docs, show_progress=False)
    
    # Print statistics
    stats = retriever.get_statistics()
    print(f"\nRetriever Statistics:")
    print(f"  Documents: {stats['num_documents']}")
    print(f"  Chunks: {stats['num_chunks']}")
    
    # Test search
    queries = [
        "What is information retrieval?",
        "How do neural networks help with retrieval?",
        "Explain TF-IDF weighting"
    ]
    
    for query in queries:
        print(f"\n{'='*50}")
        print(f"Query: {query}")
        print("-" * 50)
        
        result = retriever.search(query, top_k=3)
        
        for i, r in enumerate(result.results):
            print(f"\n{i+1}. Chunk: {r.chunk_id}")
            print(f"   Hybrid: {r.hybrid_score:.4f} | Dense: {r.dense_score:.4f} | TF-IDF: {r.tfidf_score:.4f}")
            print(f"   Text: {r.text[:100]}...")
    
    # Test different alpha values
    print(f"\n{'='*50}")
    print("Comparing alpha values:")
    query = "neural networks semantic understanding"
    
    for alpha in [0.0, 0.5, 1.0]:
        result = retriever.search(query, top_k=1, alpha=alpha)
        if result.results:
            r = result.results[0]
            print(f"  Alpha={alpha}: {r.chunk_id} (score={r.hybrid_score:.4f})")
