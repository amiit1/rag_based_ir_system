# Hybrid RAG Information Retrieval System

A lightweight, modular, and CPU-friendly Hybrid Retrieval-Augmented Generation (RAG) system combining TF-IDF sparse retrieval with dense embedding-based retrieval for improved document search and question answering.

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Mathematical Foundations](#mathematical-foundations)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Module Documentation](#module-documentation)
6. [Configuration](#configuration)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Performance Optimization](#performance-optimization)

---

## Architecture Overview

```
+------------------------------------------------------------------+
|                    HYBRID RAG IR SYSTEM                          |
+------------------------------------------------------------------+
|                                                                   |
|  +-------------+     +-------------+     +------------------+     |
|  |  Documents  | --> | Data Loader | --> |     Chunker      |     |
|  | (PDF/TXT/   |     | (Extract    |     | (Split + Overlap)|     |
|  |    DOCX)    |     |   Text)     |     |                  |     |
|  +-------------+     +-------------+     +--------+---------+     |
|                                                   |               |
|                                                   v               |
|                    +------------------------------+               |
|                    |         Chunk Store          |               |
|                    | (text, doc_id, chunk_id,     |               |
|                    |  page_number, metadata)      |               |
|                    +------------------------------+               |
|                         |                    |                    |
|                         v                    v                    |
|              +------------------+  +-------------------+          |
|              |   TF-IDF Index   |  |   Dense Index     |          |
|              | (scikit-learn)   |  | (FAISS + BGE)     |          |
|              +--------+---------+  +---------+---------+          |
|                       |                      |                    |
|                       v                      v                    |
|              +------------------+  +-------------------+          |
|              | TF-IDF Scores    |  | Dense Scores      |          |
|              | (Sparse Cosine)  |  | (Semantic Sim.)   |          |
|              +--------+---------+  +---------+---------+          |
|                       |                      |                    |
|                       +----------+-----------+                    |
|                                  |                                |
|                                  v                                |
|                       +-------------------+                       |
|                       |  Hybrid Ranker    |                       |
|                       | (Score Fusion)    |                       |
|                       | alpha*D + (1-a)*T |                       |
|                       +---------+---------+                       |
|                                 |                                 |
|                                 v                                 |
|                       +-------------------+                       |
|                       |  Top-K Chunks     |                       |
|                       +-------------------+                       |
|                                 |                                 |
|                                 v                                 |
|                       +-------------------+                       |
|                       |  RAG Generator    |                       |
|                       | (Phi-2 / Gemma)   |                       |
|                       +---------+---------+                       |
|                                 |                                 |
|                                 v                                 |
|                       +-------------------+                       |
|                       |  Grounded Answer  |                       |
|                       +-------------------+                       |
|                                                                   |
+------------------------------------------------------------------+
```

### Module Structure

```
rag_ir/
|
+-- config.py           # Configuration management
+-- data_loader.py      # Document loading (PDF/TXT/DOCX)
+-- chunker.py          # Text chunking with overlap
+-- tfidf_index.py      # TF-IDF sparse index
+-- dense_index.py      # FAISS dense index
+-- hybrid_ranker.py    # Score fusion and ranking
+-- retriever.py        # Unified retrieval interface
+-- rag_generator.py    # LLM-based answer generation
+-- app.py              # Streamlit web interface
+-- requirements.txt    # Python dependencies
+-- README.md           # This file
```

---

## Mathematical Foundations

### 1. TF-IDF (Term Frequency-Inverse Document Frequency)

TF-IDF is a numerical statistic reflecting the importance of a word in a document relative to a corpus.

#### Term Frequency (TF)

Standard TF:
$$TF(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}$$

Where $f_{t,d}$ is the raw count of term $t$ in document $d$.

Sublinear TF (used in this system):
$$TF(t, d) = 1 + \log(f_{t,d}) \text{ if } f_{t,d} > 0, \text{ else } 0$$

#### Inverse Document Frequency (IDF)

$$IDF(t) = \log\left(\frac{N}{df(t)}\right) + 1$$

Where:

- $N$ = total number of documents
- $df(t)$ = number of documents containing term $t$

#### TF-IDF Score

$$TF\text{-}IDF(t, d) = TF(t, d) \times IDF(t)$$

#### Cosine Similarity for Retrieval

For query $q$ and document $d$ represented as TF-IDF vectors:

$$\text{sim}(q, d) = \frac{\vec{q} \cdot \vec{d}}{||\vec{q}|| \times ||\vec{d}||} = \cos(\theta)$$

### 2. Dense Retrieval (Embedding-based)

Dense retrieval uses neural networks to map text to dense vectors in a continuous semantic space.

#### Embedding Function

Given an embedding model $f_\theta$:
$$\vec{v} = f_\theta(\text{text}) \in \mathbb{R}^d$$

Where $d$ is the embedding dimension (e.g., 384 for BGE-small).

#### Semantic Similarity

For normalized embeddings:
$$\text{sim}(q, d) = \vec{q}_{norm} \cdot \vec{d}_{norm} = \cos(\theta)$$

#### FAISS Index Types

| Index Type | Description                   | Use Case                |
| ---------- | ----------------------------- | ----------------------- |
| `Flat`     | Exact search (brute force)    | < 100K vectors          |
| `IVF`      | Inverted file with clustering | 100K - 10M vectors      |
| `HNSW`     | Hierarchical graph-based      | Fast approximate search |

### 3. Hybrid Score Fusion

The hybrid score combines sparse and dense retrieval scores:

$$\text{FinalScore} = \alpha \times \text{DenseScore}_{norm} + (1 - \alpha) \times \text{TFIDFScore}_{norm}$$

Where:

- $\alpha \in [0, 1]$ controls the balance
- $\alpha = 1.0$: Pure dense retrieval
- $\alpha = 0.0$: Pure TF-IDF retrieval
- $\alpha = 0.5$: Equal weighting (recommended starting point)

#### Score Normalization (Min-Max)

$$\text{score}_{norm} = \frac{\text{score} - \min}{\max - \min}$$

#### Alternative: Reciprocal Rank Fusion (RRF)

$$RRF(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

Where $k$ is a constant (typically 60) and $R$ is the set of rankings.

---

## Installation

### Prerequisites

- Python 3.8 or higher
- 8-12 GB RAM (for CPU inference)
- 5-10 GB disk space (for models)

### Step 1: Clone or Create Project Directory

```powershell
# Create project directory
mkdir rag_ir
cd rag_ir
```

### Step 2: Create Virtual Environment

```powershell
# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
source venv/bin/activate
```

### Step 3: Install Dependencies

```powershell
# Install all requirements
pip install -r requirements.txt

# For GPU support (optional):
# pip install torch --index-url https://download.pytorch.org/whl/cu118
# pip install faiss-gpu
```

### Step 4: Download Models (First Run)

Models are downloaded automatically on first use. To pre-download:

```python
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# Download embedding model
SentenceTransformer("BAAI/bge-small-en-v1.5")

# Download generator model (choose one)
AutoTokenizer.from_pretrained("microsoft/phi-2", trust_remote_code=True)
AutoModelForCausalLM.from_pretrained("microsoft/phi-2", trust_remote_code=True)
```

---

## Quick Start

### Option 1: Streamlit Web Interface

```powershell
# Run the web application
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

### Option 2: Python API

```python
from retriever import HybridRetriever
from rag_generator import RAGPipeline

# Initialize pipeline
pipeline = RAGPipeline()

# Index documents
pipeline.index_documents("path/to/documents/")

# Query
result = pipeline.query("What is the main topic?")
print(result.answer)
```

### Option 3: CLI Usage

```python
# cli_example.py
import sys
from retriever import HybridRetriever
from rag_generator import RAGGenerator

def main():
    # Initialize
    retriever = HybridRetriever()
    generator = RAGGenerator()

    # Load and index documents
    retriever.load_documents(sys.argv[1])
    retriever.index_documents()

    # Interactive query loop
    while True:
        query = input("\nEnter query (or 'quit'): ")
        if query.lower() == 'quit':
            break

        # Retrieve
        result = retriever.search(query, top_k=5)

        print("\nTop Retrieved Chunks:")
        for i, r in enumerate(result.results):
            print(f"{i+1}. [{r.hybrid_score:.3f}] {r.text[:100]}...")

        # Generate answer
        gen_result = generator.generate(query, result)
        print(f"\nAnswer: {gen_result.answer}")

if __name__ == "__main__":
    main()
```

---

## Module Documentation

### config.py

Central configuration management with dataclasses.

```python
from config import Config

config = Config()
config.retrieval.alpha = 0.6  # Adjust hybrid weight
config.chunk.chunk_size = 500  # Larger chunks
```

### data_loader.py

Unified document loading interface.

```python
from data_loader import DocumentLoader

loader = DocumentLoader()

# Load single file
doc = loader.load_file("document.pdf")

# Load directory
docs = loader.load_directory("./documents/", recursive=True)
```

### chunker.py

Text chunking with overlap.

```python
from chunker import DocumentChunker

chunker = DocumentChunker(
    chunk_size=400,      # Target tokens per chunk
    chunk_overlap=50,    # Overlap between chunks
    strategy="fixed"     # or "sentence"
)

chunks = chunker.chunk_documents(documents)
```

### tfidf_index.py

Sparse retrieval using TF-IDF.

```python
from tfidf_index import TFIDFIndex

index = TFIDFIndex(
    max_features=10000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

index.build(chunks)
results = index.search("query text", top_k=5)
```

### dense_index.py

Dense retrieval using FAISS.

```python
from dense_index import DenseIndex

index = DenseIndex(
    embedding_model="BAAI/bge-small-en-v1.5",
    index_type="Flat",
    metric="cosine"
)

index.build(chunks)
results = index.search("query text", top_k=5)
```

### hybrid_ranker.py

Score fusion for hybrid retrieval.

```python
from hybrid_ranker import HybridRanker

ranker = HybridRanker(
    alpha=0.5,
    normalization="minmax"
)

results = ranker.rank(
    dense_scores, tfidf_scores,
    chunk_ids, chunk_texts,
    top_k=5
)
```

### retriever.py

Unified retrieval interface.

```python
from retriever import HybridRetriever

retriever = HybridRetriever()
retriever.load_documents("./docs/")
retriever.index_documents()

# Search with different alpha values
result = retriever.search("query", top_k=5, alpha=0.7)
```

### rag_generator.py

Answer generation with LLM.

```python
from rag_generator import RAGGenerator

generator = RAGGenerator(
    model_name="microsoft/phi-2",
    device="cpu"
)

result = generator.generate(query, retrieved_chunks)
print(result.answer)
```

---

## Configuration

### Key Parameters

| Parameter        | Default | Description                  |
| ---------------- | ------- | ---------------------------- |
| `chunk_size`     | 400     | Target chunk size in tokens  |
| `chunk_overlap`  | 50      | Overlap between chunks       |
| `alpha`          | 0.5     | Hybrid fusion weight         |
| `top_k`          | 5       | Number of chunks to retrieve |
| `temperature`    | 0.7     | LLM generation temperature   |
| `max_new_tokens` | 512     | Maximum generated tokens     |

### Environment Variables

```powershell
# Set model cache directory
$env:TRANSFORMERS_CACHE = "D:\models\cache"
$env:SENTENCE_TRANSFORMERS_HOME = "D:\models\sentence_transformers"
```

---

## Evaluation Metrics

### Precision@K

$$P@K = \frac{|\text{Relevant docs in top K}|}{K}$$

### Recall@K

$$R@K = \frac{|\text{Relevant docs in top K}|}{|\text{Total relevant docs}|}$$

### Mean Reciprocal Rank (MRR)

$$MRR = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

Where $\text{rank}_i$ is the rank of the first relevant document for query $i$.

### Implementation

```python
def precision_at_k(retrieved_ids, relevant_ids, k):
    """Calculate Precision@K."""
    retrieved_at_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    return len(retrieved_at_k & relevant_set) / k

def recall_at_k(retrieved_ids, relevant_ids, k):
    """Calculate Recall@K."""
    retrieved_at_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0
    return len(retrieved_at_k & relevant_set) / len(relevant_set)

def mrr(rankings, relevant_ids_list):
    """Calculate Mean Reciprocal Rank."""
    reciprocal_ranks = []
    for ranking, relevant_ids in zip(rankings, relevant_ids_list):
        relevant_set = set(relevant_ids)
        for i, doc_id in enumerate(ranking):
            if doc_id in relevant_set:
                reciprocal_ranks.append(1.0 / (i + 1))
                break
        else:
            reciprocal_ranks.append(0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)
```

---

## Performance Optimization

### Memory Optimization

1. **Use CPU-optimized models**: BGE-small (33M params) instead of larger models
2. **Batch embedding generation**: Process chunks in batches of 32
3. **Lazy model loading**: Models loaded only when first needed
4. **Index persistence**: Save/load indexes to avoid recomputation

### Speed Optimization

1. **FAISS Flat index**: Use for < 100K vectors (exact search)
2. **IVF index**: Use for larger collections with acceptable approximation
3. **Sparse matrix operations**: scipy sparse matrices for TF-IDF
4. **Cached vectorizer**: Reuse fitted TF-IDF vectorizer

### Resource Requirements

| Component                 | RAM Usage | Disk Usage |
| ------------------------- | --------- | ---------- |
| BGE-small embeddings      | ~200 MB   | ~130 MB    |
| Phi-2 generator           | ~6 GB     | ~5 GB      |
| TF-IDF index (10K docs)   | ~100 MB   | ~50 MB     |
| FAISS index (10K vectors) | ~15 MB    | ~6 MB      |

---

## License

This project is provided for educational and research purposes.

## References

1. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
2. Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering.
3. Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
4. Johnson, J., et al. (2019). Billion-scale similarity search with GPUs (FAISS).
