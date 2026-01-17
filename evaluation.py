"""
Evaluation Module for Hybrid RAG Information Retrieval System.

This module provides metrics for evaluating retrieval and generation quality:
1. Precision@K - Fraction of relevant documents in top K
2. Recall@K - Fraction of relevant documents retrieved
3. Mean Reciprocal Rank (MRR) - Average inverse rank of first relevant document
4. Normalized Discounted Cumulative Gain (nDCG) - Graded relevance metric

Author: RAG-IR System
"""

import logging
import numpy as np
from typing import List, Dict, Optional, Tuple, Any, Set
from dataclasses import dataclass, field


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class EvaluationResult:
    """
    Container for evaluation metrics.
    
    Attributes:
        precision: Dictionary of Precision@K values
        recall: Dictionary of Recall@K values
        mrr: Mean Reciprocal Rank
        ndcg: Dictionary of nDCG@K values
        num_queries: Number of queries evaluated
        metadata: Additional evaluation metadata
    """
    precision: Dict[int, float] = field(default_factory=dict)
    recall: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg: Dict[int, float] = field(default_factory=dict)
    num_queries: int = 0
    metadata: Dict = field(default_factory=dict)
    
    def __repr__(self) -> str:
        return (
            f"EvaluationResult(P@5={self.precision.get(5, 0):.3f}, "
            f"R@5={self.recall.get(5, 0):.3f}, "
            f"MRR={self.mrr:.3f})"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "precision": self.precision,
            "recall": self.recall,
            "mrr": self.mrr,
            "ndcg": self.ndcg,
            "num_queries": self.num_queries,
            "metadata": self.metadata
        }


@dataclass
class QueryEvaluation:
    """
    Evaluation data for a single query.
    
    Attributes:
        query: The query string
        retrieved_ids: List of retrieved document/chunk IDs in ranked order
        relevant_ids: Set of ground truth relevant IDs
        scores: Optional list of retrieval scores
    """
    query: str
    retrieved_ids: List[str]
    relevant_ids: Set[str]
    scores: Optional[List[float]] = None


# =============================================================================
# Evaluation Metrics
# =============================================================================

class RetrievalEvaluator:
    """
    Evaluator for information retrieval metrics.
    
    Computes standard IR metrics including Precision@K, Recall@K, MRR, and nDCG.
    
    Parameters:
        k_values: List of K values for P@K and R@K (default: [1, 3, 5, 10])
    
    Usage:
        evaluator = RetrievalEvaluator()
        result = evaluator.evaluate(query_evaluations)
    """
    
    def __init__(self, k_values: List[int] = None):
        """Initialize the evaluator."""
        self.k_values = k_values or [1, 3, 5, 10]
        self.logger = logging.getLogger("RAG-IR.Evaluator")
    
    # =========================================================================
    # Individual Metrics
    # =========================================================================
    
    @staticmethod
    def precision_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int
    ) -> float:
        """
        Calculate Precision@K.
        
        P@K = |Relevant in top K| / K
        
        Args:
            retrieved_ids: List of retrieved IDs in ranked order
            relevant_ids: Set of relevant IDs
            k: Number of top results to consider
            
        Returns:
            Precision@K value in [0, 1]
        """
        if k <= 0:
            return 0.0
        
        retrieved_at_k = set(retrieved_ids[:k])
        relevant_retrieved = retrieved_at_k & relevant_ids
        
        return len(relevant_retrieved) / k
    
    @staticmethod
    def recall_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int
    ) -> float:
        """
        Calculate Recall@K.
        
        R@K = |Relevant in top K| / |Total Relevant|
        
        Args:
            retrieved_ids: List of retrieved IDs in ranked order
            relevant_ids: Set of relevant IDs
            k: Number of top results to consider
            
        Returns:
            Recall@K value in [0, 1]
        """
        if not relevant_ids:
            return 0.0
        
        retrieved_at_k = set(retrieved_ids[:k])
        relevant_retrieved = retrieved_at_k & relevant_ids
        
        return len(relevant_retrieved) / len(relevant_ids)
    
    @staticmethod
    def reciprocal_rank(
        retrieved_ids: List[str],
        relevant_ids: Set[str]
    ) -> float:
        """
        Calculate Reciprocal Rank.
        
        RR = 1 / rank of first relevant document
        
        Args:
            retrieved_ids: List of retrieved IDs in ranked order
            relevant_ids: Set of relevant IDs
            
        Returns:
            Reciprocal rank value in [0, 1]
        """
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                return 1.0 / (i + 1)
        return 0.0
    
    @staticmethod
    def average_precision(
        retrieved_ids: List[str],
        relevant_ids: Set[str]
    ) -> float:
        """
        Calculate Average Precision.
        
        AP = sum(P@k * rel(k)) / |Relevant|
        
        Args:
            retrieved_ids: List of retrieved IDs in ranked order
            relevant_ids: Set of relevant IDs
            
        Returns:
            Average Precision value in [0, 1]
        """
        if not relevant_ids:
            return 0.0
        
        precision_sum = 0.0
        relevant_count = 0
        
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                relevant_count += 1
                precision_at_i = relevant_count / (i + 1)
                precision_sum += precision_at_i
        
        return precision_sum / len(relevant_ids)
    
    @staticmethod
    def dcg_at_k(
        retrieved_ids: List[str],
        relevance_scores: Dict[str, float],
        k: int
    ) -> float:
        """
        Calculate Discounted Cumulative Gain at K.
        
        DCG@K = sum(rel_i / log2(i + 1)) for i in 1..K
        
        Args:
            retrieved_ids: List of retrieved IDs in ranked order
            relevance_scores: Dictionary mapping IDs to relevance scores
            k: Number of top results to consider
            
        Returns:
            DCG@K value
        """
        dcg = 0.0
        
        for i, doc_id in enumerate(retrieved_ids[:k]):
            rel = relevance_scores.get(doc_id, 0.0)
            # Using log2(i + 2) because i is 0-indexed
            dcg += rel / np.log2(i + 2)
        
        return dcg
    
    @staticmethod
    def ndcg_at_k(
        retrieved_ids: List[str],
        relevance_scores: Dict[str, float],
        k: int
    ) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain at K.
        
        nDCG@K = DCG@K / IDCG@K
        
        Args:
            retrieved_ids: List of retrieved IDs in ranked order
            relevance_scores: Dictionary mapping IDs to relevance scores
            k: Number of top results to consider
            
        Returns:
            nDCG@K value in [0, 1]
        """
        # Calculate DCG
        dcg = RetrievalEvaluator.dcg_at_k(retrieved_ids, relevance_scores, k)
        
        if dcg == 0:
            return 0.0
        
        # Calculate IDCG (ideal DCG with perfect ranking)
        ideal_scores = sorted(relevance_scores.values(), reverse=True)[:k]
        idcg = sum(
            score / np.log2(i + 2)
            for i, score in enumerate(ideal_scores)
        )
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    # =========================================================================
    # Aggregate Evaluation
    # =========================================================================
    
    def evaluate(
        self,
        evaluations: List[QueryEvaluation]
    ) -> EvaluationResult:
        """
        Evaluate retrieval performance across multiple queries.
        
        Args:
            evaluations: List of QueryEvaluation objects
            
        Returns:
            EvaluationResult with aggregated metrics
        """
        if not evaluations:
            return EvaluationResult()
        
        # Initialize accumulators
        precision_sums = {k: 0.0 for k in self.k_values}
        recall_sums = {k: 0.0 for k in self.k_values}
        rr_sum = 0.0
        ap_sum = 0.0
        
        num_queries = len(evaluations)
        
        for eval_item in evaluations:
            # Calculate metrics for each query
            for k in self.k_values:
                precision_sums[k] += self.precision_at_k(
                    eval_item.retrieved_ids,
                    eval_item.relevant_ids,
                    k
                )
                recall_sums[k] += self.recall_at_k(
                    eval_item.retrieved_ids,
                    eval_item.relevant_ids,
                    k
                )
            
            rr_sum += self.reciprocal_rank(
                eval_item.retrieved_ids,
                eval_item.relevant_ids
            )
            
            ap_sum += self.average_precision(
                eval_item.retrieved_ids,
                eval_item.relevant_ids
            )
        
        # Compute averages
        result = EvaluationResult(
            precision={k: v / num_queries for k, v in precision_sums.items()},
            recall={k: v / num_queries for k, v in recall_sums.items()},
            mrr=rr_sum / num_queries,
            num_queries=num_queries,
            metadata={
                "map": ap_sum / num_queries,  # Mean Average Precision
                "k_values": self.k_values
            }
        )
        
        self.logger.info(f"Evaluated {num_queries} queries: {result}")
        
        return result
    
    def evaluate_with_graded_relevance(
        self,
        evaluations: List[QueryEvaluation],
        relevance_scores: List[Dict[str, float]]
    ) -> EvaluationResult:
        """
        Evaluate with graded relevance (for nDCG).
        
        Args:
            evaluations: List of QueryEvaluation objects
            relevance_scores: List of dicts mapping IDs to relevance grades
            
        Returns:
            EvaluationResult including nDCG metrics
        """
        # First compute binary metrics
        result = self.evaluate(evaluations)
        
        # Add nDCG
        ndcg_sums = {k: 0.0 for k in self.k_values}
        
        for eval_item, rel_scores in zip(evaluations, relevance_scores):
            for k in self.k_values:
                ndcg_sums[k] += self.ndcg_at_k(
                    eval_item.retrieved_ids,
                    rel_scores,
                    k
                )
        
        result.ndcg = {
            k: v / len(evaluations)
            for k, v in ndcg_sums.items()
        }
        
        return result


# =============================================================================
# Utility Functions
# =============================================================================

def create_evaluation_from_retrieval(
    query: str,
    retrieved_ids: List[str],
    relevant_ids: List[str]
) -> QueryEvaluation:
    """
    Create QueryEvaluation from retrieval results.
    
    Args:
        query: Query string
        retrieved_ids: List of retrieved IDs
        relevant_ids: List of relevant IDs (ground truth)
        
    Returns:
        QueryEvaluation object
    """
    return QueryEvaluation(
        query=query,
        retrieved_ids=retrieved_ids,
        relevant_ids=set(relevant_ids)
    )


def print_evaluation_report(result: EvaluationResult) -> None:
    """
    Print a formatted evaluation report.
    
    Args:
        result: EvaluationResult to print
    """
    print("\n" + "=" * 50)
    print("RETRIEVAL EVALUATION REPORT")
    print("=" * 50)
    print(f"Number of queries: {result.num_queries}")
    print("-" * 50)
    
    print("\nPrecision@K:")
    for k, p in sorted(result.precision.items()):
        print(f"  P@{k}: {p:.4f}")
    
    print("\nRecall@K:")
    for k, r in sorted(result.recall.items()):
        print(f"  R@{k}: {r:.4f}")
    
    print(f"\nMRR: {result.mrr:.4f}")
    
    if result.ndcg:
        print("\nnDCG@K:")
        for k, n in sorted(result.ndcg.items()):
            print(f"  nDCG@{k}: {n:.4f}")
    
    if 'map' in result.metadata:
        print(f"\nMAP: {result.metadata['map']:.4f}")
    
    print("=" * 50 + "\n")


def compare_methods(
    evaluations_dict: Dict[str, EvaluationResult]
) -> None:
    """
    Compare evaluation results from different methods.
    
    Args:
        evaluations_dict: Dictionary mapping method names to results
    """
    print("\n" + "=" * 70)
    print("METHOD COMPARISON")
    print("=" * 70)
    
    # Header
    methods = list(evaluations_dict.keys())
    header = f"{'Metric':<15}" + "".join(f"{m:<15}" for m in methods)
    print(header)
    print("-" * 70)
    
    # Get all K values
    k_values = set()
    for result in evaluations_dict.values():
        k_values.update(result.precision.keys())
    
    # Precision
    for k in sorted(k_values):
        row = f"{'P@' + str(k):<15}"
        for method in methods:
            p = evaluations_dict[method].precision.get(k, 0)
            row += f"{p:<15.4f}"
        print(row)
    
    # Recall
    for k in sorted(k_values):
        row = f"{'R@' + str(k):<15}"
        for method in methods:
            r = evaluations_dict[method].recall.get(k, 0)
            row += f"{r:<15.4f}"
        print(row)
    
    # MRR
    row = f"{'MRR':<15}"
    for method in methods:
        mrr = evaluations_dict[method].mrr
        row += f"{mrr:<15.4f}"
    print(row)
    
    print("=" * 70 + "\n")


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing RetrievalEvaluator:")
    print("-" * 50)
    
    # Create test evaluations
    evaluations = [
        QueryEvaluation(
            query="information retrieval",
            retrieved_ids=["doc1", "doc3", "doc2", "doc5", "doc4"],
            relevant_ids={"doc1", "doc2", "doc4"}
        ),
        QueryEvaluation(
            query="machine learning",
            retrieved_ids=["doc2", "doc1", "doc4", "doc3", "doc5"],
            relevant_ids={"doc1", "doc3"}
        ),
        QueryEvaluation(
            query="neural networks",
            retrieved_ids=["doc3", "doc5", "doc1", "doc2", "doc4"],
            relevant_ids={"doc1", "doc2", "doc3"}
        ),
    ]
    
    # Evaluate
    evaluator = RetrievalEvaluator(k_values=[1, 3, 5])
    result = evaluator.evaluate(evaluations)
    
    # Print report
    print_evaluation_report(result)
    
    # Test individual metrics
    print("\nIndividual Metric Tests:")
    retrieved = ["doc1", "doc3", "doc2", "doc5", "doc4"]
    relevant = {"doc1", "doc2", "doc4"}
    
    print(f"P@1: {RetrievalEvaluator.precision_at_k(retrieved, relevant, 1):.3f}")
    print(f"P@3: {RetrievalEvaluator.precision_at_k(retrieved, relevant, 3):.3f}")
    print(f"P@5: {RetrievalEvaluator.precision_at_k(retrieved, relevant, 5):.3f}")
    print(f"R@3: {RetrievalEvaluator.recall_at_k(retrieved, relevant, 3):.3f}")
    print(f"RR: {RetrievalEvaluator.reciprocal_rank(retrieved, relevant):.3f}")
    print(f"AP: {RetrievalEvaluator.average_precision(retrieved, relevant):.3f}")
