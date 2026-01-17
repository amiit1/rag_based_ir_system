"""
Hybrid Ranker Module for Hybrid RAG Information Retrieval System.

This module implements hybrid ranking by combining sparse (TF-IDF) and dense
(embedding-based) retrieval scores using weighted score fusion.

Mathematical Background:
------------------------
Hybrid retrieval combines the strengths of lexical (TF-IDF) and semantic (dense)
matching to improve retrieval quality.

Score Normalization:
    Before combining scores from different retrieval methods, they must be
    normalized to a common scale.
    
    Min-Max Normalization:
        score_norm = (score - min) / (max - min)
    
    Z-Score Normalization:
        score_norm = (score - mean) / std

Linear Score Fusion:
    The hybrid score is computed as a weighted combination:
    
    FinalScore = alpha * DenseScore_norm + (1 - alpha) * TFIDFScore_norm
    
    Where:
    - alpha in [0, 1] controls the balance between methods
    - alpha = 1.0: Pure dense retrieval
    - alpha = 0.0: Pure TF-IDF retrieval
    - alpha = 0.5: Equal weighting

Alternative Fusion Methods:
    - Reciprocal Rank Fusion (RRF): score = sum(1 / (k + rank_i))
    - CombMNZ: score = count * sum(scores) where count is overlap
    - Borda Count: rank-based voting

Author: RAG-IR System
"""

import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum


# =============================================================================
# Data Structures
# =============================================================================

class NormalizationMethod(Enum):
    """Enumeration of score normalization methods."""
    MINMAX = "minmax"
    ZSCORE = "zscore"
    NONE = "none"


class FusionMethod(Enum):
    """Enumeration of score fusion methods."""
    LINEAR = "linear"
    RRF = "rrf"  # Reciprocal Rank Fusion
    COMBMNZ = "combmnz"


@dataclass
class HybridSearchResult:
    """
    Result from hybrid search combining multiple retrieval methods.
    
    Attributes:
        chunk_id: ID of the matched chunk
        chunk_index: Index in the chunk list
        text: Chunk text content
        hybrid_score: Combined fusion score
        dense_score: Score from dense retrieval (before normalization)
        tfidf_score: Score from TF-IDF retrieval (before normalization)
        dense_score_norm: Normalized dense score
        tfidf_score_norm: Normalized TF-IDF score
        metadata: Additional metadata
    """
    chunk_id: str
    chunk_index: int
    text: str
    hybrid_score: float
    dense_score: float
    tfidf_score: float
    dense_score_norm: float = 0.0
    tfidf_score_norm: float = 0.0
    metadata: Dict = field(default_factory=dict)
    
    def __repr__(self) -> str:
        return (
            f"HybridResult(chunk={self.chunk_id}, "
            f"hybrid={self.hybrid_score:.4f}, "
            f"dense={self.dense_score:.4f}, "
            f"tfidf={self.tfidf_score:.4f})"
        )


# =============================================================================
# Score Normalization
# =============================================================================

class ScoreNormalizer:
    """
    Utility class for normalizing retrieval scores.
    
    Provides various normalization methods to bring scores from different
    retrieval systems to a comparable scale.
    """
    
    @staticmethod
    def minmax_normalize(
        scores: np.ndarray,
        epsilon: float = 1e-10
    ) -> np.ndarray:
        """
        Apply min-max normalization to scores.
        
        Transforms scores to [0, 1] range:
        score_norm = (score - min) / (max - min)
        
        Args:
            scores: Array of scores to normalize
            epsilon: Small value to prevent division by zero
            
        Returns:
            Normalized scores in [0, 1] range
        """
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        range_score = max_score - min_score
        if range_score < epsilon:
            # All scores are the same
            return np.ones_like(scores) * 0.5
        
        return (scores - min_score) / range_score
    
    @staticmethod
    def zscore_normalize(
        scores: np.ndarray,
        epsilon: float = 1e-10
    ) -> np.ndarray:
        """
        Apply z-score normalization to scores.
        
        Transforms scores to have mean=0, std=1, then clips to [0, 1]:
        score_norm = (score - mean) / std
        
        Args:
            scores: Array of scores to normalize
            epsilon: Small value to prevent division by zero
            
        Returns:
            Normalized scores
        """
        mean = np.mean(scores)
        std = np.std(scores)
        
        if std < epsilon:
            return np.ones_like(scores) * 0.5
        
        normalized = (scores - mean) / std
        
        # Clip to reasonable range and scale to [0, 1]
        # Assuming most scores fall within 3 standard deviations
        normalized = np.clip(normalized, -3, 3)
        normalized = (normalized + 3) / 6  # Scale to [0, 1]
        
        return normalized
    
    @staticmethod
    def normalize(
        scores: np.ndarray,
        method: NormalizationMethod = NormalizationMethod.MINMAX
    ) -> np.ndarray:
        """
        Normalize scores using the specified method.
        
        Args:
            scores: Array of scores to normalize
            method: Normalization method to use
            
        Returns:
            Normalized scores
        """
        if method == NormalizationMethod.MINMAX:
            return ScoreNormalizer.minmax_normalize(scores)
        elif method == NormalizationMethod.ZSCORE:
            return ScoreNormalizer.zscore_normalize(scores)
        else:
            return scores


# =============================================================================
# Score Fusion
# =============================================================================

class ScoreFusion:
    """
    Utility class for combining scores from multiple retrieval methods.
    """
    
    @staticmethod
    def linear_fusion(
        dense_scores: np.ndarray,
        tfidf_scores: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Compute linear weighted combination of scores.
        
        FinalScore = alpha * DenseScore + (1 - alpha) * TFIDFScore
        
        Args:
            dense_scores: Normalized dense retrieval scores
            tfidf_scores: Normalized TF-IDF scores
            alpha: Weight for dense scores (1 - alpha for TF-IDF)
            
        Returns:
            Fused scores
        """
        return alpha * dense_scores + (1 - alpha) * tfidf_scores
    
    @staticmethod
    def reciprocal_rank_fusion(
        rankings: List[np.ndarray],
        k: int = 60
    ) -> np.ndarray:
        """
        Compute Reciprocal Rank Fusion (RRF) scores.
        
        RRF(d) = sum(1 / (k + rank_i(d)))
        
        Where rank_i(d) is the rank of document d in ranking i.
        
        Args:
            rankings: List of arrays containing document indices in ranked order
            k: Constant to prevent high scores for top-ranked documents
            
        Returns:
            RRF scores for each document
        """
        n_docs = max(len(ranking) for ranking in rankings)
        rrf_scores = np.zeros(n_docs)
        
        for ranking in rankings:
            for rank, doc_idx in enumerate(ranking):
                if doc_idx < n_docs:
                    rrf_scores[doc_idx] += 1.0 / (k + rank + 1)
        
        return rrf_scores
    
    @staticmethod
    def combmnz(
        score_lists: List[np.ndarray],
        threshold: float = 0.0
    ) -> np.ndarray:
        """
        Compute CombMNZ fusion scores.
        
        CombMNZ(d) = count(d) * sum(score_i(d))
        
        Where count(d) is the number of systems that retrieved document d.
        
        Args:
            score_lists: List of score arrays from different systems
            threshold: Minimum score to consider a document as retrieved
            
        Returns:
            CombMNZ scores
        """
        n_docs = len(score_lists[0])
        counts = np.zeros(n_docs)
        sums = np.zeros(n_docs)
        
        for scores in score_lists:
            retrieved = scores > threshold
            counts += retrieved.astype(float)
            sums += scores
        
        return counts * sums


# =============================================================================
# Hybrid Ranker Implementation
# =============================================================================

class HybridRanker:
    """
    Hybrid ranker combining TF-IDF and dense retrieval scores.
    
    This class provides:
    1. Score normalization
    2. Score fusion using configurable methods
    3. Ranking and filtering of results
    
    Parameters:
        alpha: Weight for dense scores in linear fusion (default: 0.5)
        normalization: Score normalization method (default: minmax)
        fusion_method: Score fusion method (default: linear)
        min_score_threshold: Minimum score to include in results
    
    Usage:
        ranker = HybridRanker(alpha=0.6)
        results = ranker.rank(dense_scores, tfidf_scores, chunks, top_k=5)
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        normalization: str = "minmax",
        fusion_method: str = "linear",
        min_score_threshold: float = 0.0
    ):
        """Initialize the hybrid ranker."""
        self.logger = logging.getLogger("RAG-IR.HybridRanker")
        
        # Validate alpha
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Alpha must be in [0, 1], got {alpha}")
        
        self.alpha = alpha
        self.min_score_threshold = min_score_threshold
        
        # Set normalization method
        try:
            self.normalization = NormalizationMethod(normalization.lower())
        except ValueError:
            self.logger.warning(
                f"Unknown normalization method: {normalization}, using minmax"
            )
            self.normalization = NormalizationMethod.MINMAX
        
        # Set fusion method
        try:
            self.fusion_method = FusionMethod(fusion_method.lower())
        except ValueError:
            self.logger.warning(
                f"Unknown fusion method: {fusion_method}, using linear"
            )
            self.fusion_method = FusionMethod.LINEAR
        
        self.logger.info(
            f"Initialized HybridRanker: alpha={alpha}, "
            f"normalization={self.normalization.value}, "
            f"fusion={self.fusion_method.value}"
        )
    
    def rank(
        self,
        dense_scores: np.ndarray,
        tfidf_scores: np.ndarray,
        chunk_ids: List[str],
        chunk_texts: List[str],
        top_k: int = 5,
        metadata: Optional[List[Dict]] = None
    ) -> List[HybridSearchResult]:
        """
        Rank chunks using hybrid score fusion.
        
        This method:
        1. Normalizes scores from both retrieval methods
        2. Computes fused scores
        3. Ranks and filters results
        4. Returns top-k results with detailed scores
        
        Args:
            dense_scores: Raw scores from dense retrieval
            tfidf_scores: Raw scores from TF-IDF retrieval
            chunk_ids: List of chunk IDs
            chunk_texts: List of chunk texts
            top_k: Number of results to return
            metadata: Optional list of metadata dicts for each chunk
            
        Returns:
            List of HybridSearchResult objects sorted by hybrid score
        """
        n_chunks = len(chunk_ids)
        
        # Validate inputs
        if len(dense_scores) != n_chunks or len(tfidf_scores) != n_chunks:
            raise ValueError("Score arrays must match number of chunks")
        if len(chunk_texts) != n_chunks:
            raise ValueError("Chunk texts must match number of chunks")
        
        # Convert to numpy arrays if needed
        dense_scores = np.asarray(dense_scores, dtype=np.float32)
        tfidf_scores = np.asarray(tfidf_scores, dtype=np.float32)
        
        # Normalize scores
        dense_scores_norm = ScoreNormalizer.normalize(
            dense_scores, self.normalization
        )
        tfidf_scores_norm = ScoreNormalizer.normalize(
            tfidf_scores, self.normalization
        )
        
        # Compute fused scores
        if self.fusion_method == FusionMethod.LINEAR:
            hybrid_scores = ScoreFusion.linear_fusion(
                dense_scores_norm,
                tfidf_scores_norm,
                self.alpha
            )
        elif self.fusion_method == FusionMethod.RRF:
            # Convert scores to rankings
            dense_ranking = np.argsort(dense_scores)[::-1]
            tfidf_ranking = np.argsort(tfidf_scores)[::-1]
            hybrid_scores = ScoreFusion.reciprocal_rank_fusion(
                [dense_ranking, tfidf_ranking]
            )
        elif self.fusion_method == FusionMethod.COMBMNZ:
            hybrid_scores = ScoreFusion.combmnz(
                [dense_scores_norm, tfidf_scores_norm]
            )
        else:
            hybrid_scores = dense_scores_norm  # Fallback
        
        # Get top-k indices
        top_k = min(top_k, n_chunks)
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            hybrid_score = float(hybrid_scores[idx])
            
            # Apply minimum score threshold
            if hybrid_score < self.min_score_threshold:
                continue
            
            result = HybridSearchResult(
                chunk_id=chunk_ids[idx],
                chunk_index=int(idx),
                text=chunk_texts[idx],
                hybrid_score=hybrid_score,
                dense_score=float(dense_scores[idx]),
                tfidf_score=float(tfidf_scores[idx]),
                dense_score_norm=float(dense_scores_norm[idx]),
                tfidf_score_norm=float(tfidf_scores_norm[idx]),
                metadata=metadata[idx] if metadata else {}
            )
            results.append(result)
        
        self.logger.debug(
            f"Hybrid ranking returned {len(results)} results "
            f"(alpha={self.alpha})"
        )
        
        return results
    
    def update_alpha(self, alpha: float) -> None:
        """
        Update the alpha parameter for score fusion.
        
        Args:
            alpha: New alpha value in [0, 1]
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Alpha must be in [0, 1], got {alpha}")
        
        self.alpha = alpha
        self.logger.info(f"Updated alpha to {alpha}")
    
    def get_score_statistics(
        self,
        dense_scores: np.ndarray,
        tfidf_scores: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compute statistics for score distributions.
        
        Useful for debugging and understanding score characteristics.
        
        Args:
            dense_scores: Dense retrieval scores
            tfidf_scores: TF-IDF scores
            
        Returns:
            Dictionary of statistics for both score types
        """
        return {
            "dense": {
                "min": float(np.min(dense_scores)),
                "max": float(np.max(dense_scores)),
                "mean": float(np.mean(dense_scores)),
                "std": float(np.std(dense_scores)),
                "nonzero": int(np.sum(dense_scores > 0))
            },
            "tfidf": {
                "min": float(np.min(tfidf_scores)),
                "max": float(np.max(tfidf_scores)),
                "mean": float(np.mean(tfidf_scores)),
                "std": float(np.std(tfidf_scores)),
                "nonzero": int(np.sum(tfidf_scores > 0))
            }
        }


# =============================================================================
# Utility Functions
# =============================================================================

def create_hybrid_ranker_from_config(config: Any) -> HybridRanker:
    """
    Create a HybridRanker from a configuration object.
    
    Args:
        config: Configuration object with retrieval settings
        
    Returns:
        Configured HybridRanker instance
    """
    return HybridRanker(
        alpha=config.retrieval.alpha,
        normalization=config.retrieval.normalization_method,
        min_score_threshold=config.retrieval.min_score_threshold
    )


def find_optimal_alpha(
    dense_scores: np.ndarray,
    tfidf_scores: np.ndarray,
    relevance_labels: np.ndarray,
    metric: str = "precision",
    k: int = 10,
    num_steps: int = 11
) -> Tuple[float, float]:
    """
    Find optimal alpha by grid search (if relevance labels are available).
    
    Args:
        dense_scores: Dense retrieval scores
        tfidf_scores: TF-IDF scores
        relevance_labels: Binary relevance labels (1 = relevant, 0 = not)
        metric: Evaluation metric ("precision" or "recall")
        k: Number of top results to evaluate
        num_steps: Number of alpha values to try
        
    Returns:
        Tuple of (optimal_alpha, best_score)
    """
    best_alpha = 0.5
    best_score = 0.0
    
    # Normalize scores
    dense_norm = ScoreNormalizer.minmax_normalize(dense_scores)
    tfidf_norm = ScoreNormalizer.minmax_normalize(tfidf_scores)
    
    for alpha in np.linspace(0, 1, num_steps):
        hybrid = alpha * dense_norm + (1 - alpha) * tfidf_norm
        top_k_indices = np.argsort(hybrid)[::-1][:k]
        
        relevant_at_k = relevance_labels[top_k_indices]
        
        if metric == "precision":
            score = np.mean(relevant_at_k)
        else:  # recall
            total_relevant = np.sum(relevance_labels)
            if total_relevant > 0:
                score = np.sum(relevant_at_k) / total_relevant
            else:
                score = 0.0
        
        if score > best_score:
            best_score = score
            best_alpha = alpha
    
    return best_alpha, best_score


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing HybridRanker:")
    print("-" * 50)
    
    # Create test data
    n_chunks = 10
    np.random.seed(42)
    
    chunk_ids = [f"chunk_{i}" for i in range(n_chunks)]
    chunk_texts = [f"This is test chunk number {i}." for i in range(n_chunks)]
    
    # Simulated scores (different distributions)
    dense_scores = np.array([0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01])
    tfidf_scores = np.array([0.3, 0.8, 0.4, 0.7, 0.2, 0.6, 0.1, 0.5, 0.15, 0.02])
    
    # Test hybrid ranker
    ranker = HybridRanker(alpha=0.5, normalization="minmax")
    
    # Get statistics
    stats = ranker.get_score_statistics(dense_scores, tfidf_scores)
    print(f"\nScore Statistics:")
    print(f"  Dense: mean={stats['dense']['mean']:.3f}, std={stats['dense']['std']:.3f}")
    print(f"  TF-IDF: mean={stats['tfidf']['mean']:.3f}, std={stats['tfidf']['std']:.3f}")
    
    # Rank with different alpha values
    for alpha in [0.0, 0.3, 0.5, 0.7, 1.0]:
        ranker.update_alpha(alpha)
        results = ranker.rank(
            dense_scores, tfidf_scores,
            chunk_ids, chunk_texts,
            top_k=5
        )
        
        print(f"\nAlpha = {alpha}:")
        for i, result in enumerate(results):
            print(
                f"  {i+1}. {result.chunk_id}: "
                f"hybrid={result.hybrid_score:.3f}, "
                f"dense={result.dense_score:.3f}, "
                f"tfidf={result.tfidf_score:.3f}"
            )
    
    # Test with simulated relevance labels
    relevance_labels = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    optimal_alpha, best_score = find_optimal_alpha(
        dense_scores, tfidf_scores, relevance_labels,
        metric="precision", k=3
    )
    print(f"\nOptimal alpha: {optimal_alpha:.2f} (P@3 = {best_score:.3f})")
