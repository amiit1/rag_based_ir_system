"""
Configuration Module for Hybrid RAG Information Retrieval System.

This module contains all hyperparameters, model configurations, and system settings.
All parameters are centralized here for easy modification and reproducibility.

Author: RAG-IR System
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional
import logging

# =============================================================================
# Logging Configuration
# =============================================================================

def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Configure and return a logger instance.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Returns:
        Configured logger instance
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    return logging.getLogger("RAG-IR")


# =============================================================================
# Path Configuration
# =============================================================================

@dataclass
class PathConfig:
    """Configuration for all file and directory paths."""
    
    # Base directories
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    data_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data"
    ))
    index_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "indexes"
    ))
    
    # Index file paths
    tfidf_vectorizer_path: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "indexes", "tfidf_vectorizer.pkl"
    ))
    tfidf_matrix_path: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "indexes", "tfidf_matrix.pkl"
    ))
    faiss_index_path: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "indexes", "faiss_index.bin"
    ))
    chunks_metadata_path: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "indexes", "chunks_metadata.pkl"
    ))
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.index_dir, exist_ok=True)


# =============================================================================
# Model Configuration
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for embedding and generation models."""
    
    # Embedding model options:
    # - "BAAI/bge-small-en-v1.5" (recommended, 33M params)
    # - "sentence-transformers/all-MiniLM-L6-v2" (22M params)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    
    # Generator LLM options:
    # - "TinyLlama/TinyLlama-1.1B-Chat-v1.0" (1.1B params, open access)
    generator_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    # Model precision settings for CPU efficiency
    use_float16: bool = False  # Set to False for CPU compatibility
    
    # Device configuration
    device: str = "cpu"
    
    # Batch size for embedding generation
    embedding_batch_size: int = 32
    
    # Maximum sequence length for embedding model
    max_embedding_length: int = 512


# =============================================================================
# Chunking Configuration
# =============================================================================

@dataclass
class ChunkConfig:
    """Configuration for document chunking."""
    
    # Chunk size in tokens/characters
    chunk_size: int = 400
    
    # Overlap between consecutive chunks
    chunk_overlap: int = 50
    
    # Minimum chunk size (chunks smaller than this are discarded)
    min_chunk_size: int = 50
    
    # Tokenizer for chunk size estimation
    # Options: "simple" (whitespace), "tiktoken"
    tokenizer_type: str = "simple"


# =============================================================================
# Retrieval Configuration
# =============================================================================

@dataclass
class RetrievalConfig:
    """Configuration for hybrid retrieval."""
    
    # Number of top chunks to retrieve
    top_k: int = 5
    
    # Alpha parameter for hybrid score fusion
    # FinalScore = alpha * DenseScore + (1 - alpha) * TFIDFScore
    # alpha = 1.0: Pure dense retrieval
    # alpha = 0.0: Pure TF-IDF retrieval
    # alpha = 0.5: Equal weighting (recommended starting point)
    alpha: float = 0.5
    
    # Score normalization method: "minmax" or "zscore"
    normalization_method: str = "minmax"
    
    # Minimum score threshold (chunks below this are filtered)
    min_score_threshold: float = 0.0


# =============================================================================
# Generation Configuration
# =============================================================================

@dataclass
class GenerationConfig:
    """Configuration for RAG generation."""
    
    # Maximum new tokens to generate
    max_new_tokens: int = 512
    
    # Temperature for generation (lower = more deterministic)
    temperature: float = 0.7
    
    # Top-p (nucleus) sampling
    top_p: float = 0.9
    
    # Top-k sampling
    top_k: int = 50
    
    # Repetition penalty
    repetition_penalty: float = 1.1
    
    # Enable streaming generation
    use_streaming: bool = True
    
    # Prompt template for RAG
    prompt_template: str = """You are an information retrieval assistant.
Answer strictly from the provided context.
If the answer is not in the context, say: "Information not found in the documents."

Context:
{context}

Question:
{question}

Answer:"""


# =============================================================================
# TF-IDF Configuration
# =============================================================================

@dataclass
class TFIDFConfig:
    """Configuration for TF-IDF indexing."""
    
    # Maximum number of features (vocabulary size)
    max_features: int = 10000
    
    # N-gram range
    ngram_range: tuple = (1, 2)
    
    # Minimum document frequency
    min_df: int = 1
    
    # Maximum document frequency (proportion)
    max_df: float = 0.95
    
    # Use sublinear TF scaling (1 + log(tf))
    sublinear_tf: bool = True
    
    # Stopwords: "english" or None
    stop_words: Optional[str] = "english"


# =============================================================================
# FAISS Configuration
# =============================================================================

@dataclass
class FAISSConfig:
    """Configuration for FAISS dense index."""
    
    # Index type options:
    # - "Flat": Exact search (recommended for < 100k vectors)
    # - "IVF": Approximate search with inverted file
    # - "HNSW": Hierarchical Navigable Small World graphs
    index_type: str = "Flat"
    
    # Number of clusters for IVF index
    n_clusters: int = 100
    
    # Number of probes for IVF search
    n_probes: int = 10
    
    # Similarity metric: "cosine" or "l2"
    metric: str = "cosine"


# =============================================================================
# Evaluation Configuration
# =============================================================================

@dataclass
class EvaluationConfig:
    """Configuration for evaluation metrics."""
    
    # K values for Precision@k and Recall@k
    k_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    
    # Random seed for reproducibility
    random_seed: int = 42


# =============================================================================
# Main Configuration Class
# =============================================================================

@dataclass
class Config:
    """
    Main configuration class aggregating all sub-configurations.
    
    Usage:
        config = Config()
        print(config.model.embedding_model_name)
        print(config.retrieval.top_k)
    """
    
    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    tfidf: TFIDFConfig = field(default_factory=TFIDFConfig)
    faiss: FAISSConfig = field(default_factory=FAISSConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Logging level
    log_level: str = "INFO"
    
    def __post_init__(self):
        """Initialize logger after config creation."""
        self.logger = setup_logging(self.log_level)


# =============================================================================
# Default Configuration Instance
# =============================================================================

# Create a default configuration instance for easy import
default_config = Config()


if __name__ == "__main__":
    # Test configuration
    config = Config()
    print("Configuration loaded successfully!")
    print(f"Embedding Model: {config.model.embedding_model_name}")
    print(f"Generator Model: {config.model.generator_model_name}")
    print(f"Chunk Size: {config.chunk.chunk_size}")
    print(f"Hybrid Alpha: {config.retrieval.alpha}")
    print(f"Top-K: {config.retrieval.top_k}")
