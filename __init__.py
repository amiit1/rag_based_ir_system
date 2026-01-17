"""
Hybrid RAG Information Retrieval System

A lightweight, modular, and CPU-friendly Hybrid Retrieval-Augmented Generation
system combining TF-IDF sparse retrieval with dense embedding-based retrieval.

Modules:
    - config: Configuration management
    - data_loader: Document loading (PDF/TXT/DOCX)
    - chunker: Text chunking with overlap
    - tfidf_index: TF-IDF sparse index
    - dense_index: FAISS dense index
    - hybrid_ranker: Score fusion and ranking
    - retriever: Unified retrieval interface
    - rag_generator: LLM-based answer generation
    - evaluation: Retrieval evaluation metrics

Quick Start:
    from rag_ir import RAGPipeline
    
    pipeline = RAGPipeline()
    pipeline.index_documents("path/to/documents/")
    result = pipeline.query("What is information retrieval?")
    print(result.answer)

Author: RAG-IR System
"""

__version__ = "1.0.0"
__author__ = "RAG-IR System"

# Import main classes for convenient access
from config import Config, default_config
from data_loader import Document, DocumentLoader
from chunker import Chunk, DocumentChunker
from tfidf_index import TFIDFIndex
from dense_index import DenseIndex, EmbeddingModel
from hybrid_ranker import HybridRanker, HybridSearchResult
from retriever import HybridRetriever, RetrievalResult
from rag_generator import RAGGenerator, RAGPipeline, GenerationResult
from evaluation import RetrievalEvaluator, EvaluationResult

# Define public API
__all__ = [
    # Configuration
    "Config",
    "default_config",
    
    # Data structures
    "Document",
    "Chunk",
    "HybridSearchResult",
    "RetrievalResult",
    "GenerationResult",
    "EvaluationResult",
    
    # Main classes
    "DocumentLoader",
    "DocumentChunker",
    "TFIDFIndex",
    "DenseIndex",
    "EmbeddingModel",
    "HybridRanker",
    "HybridRetriever",
    "RAGGenerator",
    "RAGPipeline",
    "RetrievalEvaluator",
]
