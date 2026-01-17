"""
Text Chunking Module for Hybrid RAG Information Retrieval System.

This module implements document chunking strategies for preparing text
for indexing and retrieval. Chunking is essential for:
1. Fitting text within embedding model context limits
2. Creating granular retrieval units
3. Improving retrieval precision

The module supports overlapping chunks to preserve context at boundaries.

Author: RAG-IR System
"""

import re
import logging
from typing import List, Dict, Optional, Generator, Tuple
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

from data_loader import Document


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class Chunk:
    """
    Represents a text chunk with metadata for retrieval.
    
    Attributes:
        chunk_id: Unique identifier for the chunk
        doc_id: ID of the parent document
        text: The chunk text content
        start_char: Starting character position in original document
        end_char: Ending character position in original document
        chunk_index: Index of this chunk within the document
        page_number: Page number (if applicable)
        metadata: Additional metadata dictionary
    """
    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    chunk_index: int
    page_number: Optional[int] = None
    metadata: Dict = field(default_factory=dict)
    
    def __repr__(self) -> str:
        preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return f"Chunk(id={self.chunk_id}, doc={self.doc_id}, len={len(self.text)}, text='{preview}')"
    
    def __len__(self) -> int:
        return len(self.text)


# =============================================================================
# Tokenizer Utilities
# =============================================================================

class SimpleTokenizer:
    """
    Simple whitespace-based tokenizer for chunk size estimation.
    
    This provides a fast approximation of token count without requiring
    heavy NLP libraries. For more accurate tokenization, use TiktokenTokenizer.
    """
    
    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Split text into tokens using whitespace."""
        return text.split()
    
    @staticmethod
    def count_tokens(text: str) -> int:
        """Count approximate tokens in text."""
        return len(text.split())
    
    @staticmethod
    def detokenize(tokens: List[str]) -> str:
        """Join tokens back into text."""
        return ' '.join(tokens)


class CharacterTokenizer:
    """
    Character-based tokenizer for precise chunking.
    
    Uses character count directly, which is useful when the downstream
    model has character-based limits rather than token-based.
    """
    
    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Split text into characters."""
        return list(text)
    
    @staticmethod
    def count_tokens(text: str) -> int:
        """Count characters in text."""
        return len(text)
    
    @staticmethod
    def detokenize(tokens: List[str]) -> str:
        """Join characters back into text."""
        return ''.join(tokens)


# =============================================================================
# Abstract Chunking Strategy
# =============================================================================

class BaseChunker(ABC):
    """Abstract base class for chunking strategies."""
    
    @abstractmethod
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Split text into chunks.
        
        Args:
            text: Text to chunk
            doc_id: Document ID for metadata
            
        Returns:
            List of Chunk objects
        """
        pass


# =============================================================================
# Fixed-Size Chunker with Overlap
# =============================================================================

class FixedSizeChunker(BaseChunker):
    """
    Fixed-size chunking with configurable overlap.
    
    This is the primary chunking strategy for RAG systems. It creates chunks
    of approximately equal size with overlap to preserve context at boundaries.
    
    Parameters:
        chunk_size: Target size of each chunk (in tokens/characters)
        chunk_overlap: Number of tokens/characters to overlap between chunks
        min_chunk_size: Minimum size for a chunk to be valid
        tokenizer_type: Type of tokenizer ("simple" or "character")
    """
    
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        min_chunk_size: int = 50,
        tokenizer_type: str = "simple"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.logger = logging.getLogger("RAG-IR.FixedSizeChunker")
        
        # Select tokenizer
        if tokenizer_type == "simple":
            self.tokenizer = SimpleTokenizer()
        elif tokenizer_type == "character":
            self.tokenizer = CharacterTokenizer()
        else:
            raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")
        
        self.tokenizer_type = tokenizer_type
        
        self.logger.info(
            f"Initialized FixedSizeChunker: size={chunk_size}, "
            f"overlap={chunk_overlap}, tokenizer={tokenizer_type}"
        )
    
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Split text into fixed-size overlapping chunks.
        
        Algorithm:
        1. Tokenize the entire text
        2. Create chunks of chunk_size tokens
        3. Slide window by (chunk_size - overlap) tokens
        4. Track character positions for each chunk
        
        Args:
            text: Text to chunk
            doc_id: Document ID for metadata
            
        Returns:
            List of Chunk objects
        """
        if not text or not text.strip():
            self.logger.warning(f"Empty text provided for document {doc_id}")
            return []
        
        chunks = []
        
        # Tokenize text
        tokens = self.tokenizer.tokenize(text)
        total_tokens = len(tokens)
        
        if total_tokens == 0:
            return []
        
        # Calculate step size (non-overlapping portion)
        step_size = max(1, self.chunk_size - self.chunk_overlap)
        
        # Track character position for accurate start/end positions
        char_positions = self._compute_token_positions(text, tokens)
        
        chunk_index = 0
        start_token = 0
        
        while start_token < total_tokens:
            # Get end token position
            end_token = min(start_token + self.chunk_size, total_tokens)
            
            # Extract chunk tokens
            chunk_tokens = tokens[start_token:end_token]
            
            # Skip if chunk is too small (except for last chunk)
            if len(chunk_tokens) < self.min_chunk_size and start_token + len(chunk_tokens) < total_tokens:
                start_token += step_size
                continue
            
            # Reconstruct chunk text
            chunk_text = self.tokenizer.detokenize(chunk_tokens)
            
            # Get character positions
            start_char = char_positions[start_token][0] if start_token < len(char_positions) else 0
            end_char = char_positions[end_token - 1][1] if end_token <= len(char_positions) else len(text)
            
            # Detect page number from text markers
            page_number = self._extract_page_number(chunk_text)
            
            # Create chunk object
            chunk = Chunk(
                chunk_id=f"{doc_id}_chunk_{chunk_index:04d}",
                doc_id=doc_id,
                text=chunk_text.strip(),
                start_char=start_char,
                end_char=end_char,
                chunk_index=chunk_index,
                page_number=page_number,
                metadata={
                    "token_count": len(chunk_tokens),
                    "char_count": len(chunk_text)
                }
            )
            
            chunks.append(chunk)
            chunk_index += 1
            
            # Move to next chunk
            start_token += step_size
            
            # Break if we've covered all content
            if end_token >= total_tokens:
                break
        
        self.logger.info(
            f"Created {len(chunks)} chunks from document {doc_id} "
            f"({total_tokens} tokens)"
        )
        
        return chunks
    
    def _compute_token_positions(
        self,
        text: str,
        tokens: List[str]
    ) -> List[Tuple[int, int]]:
        """
        Compute character positions for each token.
        
        Args:
            text: Original text
            tokens: List of tokens
            
        Returns:
            List of (start_char, end_char) tuples for each token
        """
        positions = []
        current_pos = 0
        
        for token in tokens:
            # Find token in text starting from current position
            token_start = text.find(token, current_pos)
            
            if token_start == -1:
                # Fallback: use current position
                token_start = current_pos
            
            token_end = token_start + len(token)
            positions.append((token_start, token_end))
            current_pos = token_end
        
        return positions
    
    def _extract_page_number(self, text: str) -> Optional[int]:
        """
        Extract page number from text markers like [Page X].
        
        Args:
            text: Chunk text
            
        Returns:
            Page number if found, None otherwise
        """
        match = re.search(r'\[Page\s+(\d+)\]', text)
        if match:
            return int(match.group(1))
        return None


# =============================================================================
# Sentence-Aware Chunker
# =============================================================================

class SentenceChunker(BaseChunker):
    """
    Sentence-aware chunking that respects sentence boundaries.
    
    This chunker tries to keep sentences intact when possible, creating
    more semantically coherent chunks at the expense of less uniform sizes.
    
    Parameters:
        max_chunk_size: Maximum size of each chunk
        min_chunk_size: Minimum size for a chunk
        overlap_sentences: Number of sentences to overlap
    """
    
    def __init__(
        self,
        max_chunk_size: int = 400,
        min_chunk_size: int = 100,
        overlap_sentences: int = 1
    ):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_sentences = overlap_sentences
        self.logger = logging.getLogger("RAG-IR.SentenceChunker")
        
        # Sentence splitting pattern
        self.sentence_pattern = re.compile(
            r'(?<=[.!?])\s+(?=[A-Z])|'  # Standard sentence end
            r'(?<=[.!?])\s*\n+'          # Sentence end followed by newline
        )
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = self.sentence_pattern.split(text)
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Split text into sentence-aware chunks.
        
        Args:
            text: Text to chunk
            doc_id: Document ID for metadata
            
        Returns:
            List of Chunk objects
        """
        if not text or not text.strip():
            return []
        
        sentences = self._split_sentences(text)
        
        if not sentences:
            return []
        
        chunks = []
        chunk_index = 0
        current_sentences = []
        current_length = 0
        
        i = 0
        while i < len(sentences):
            sentence = sentences[i]
            sentence_length = len(sentence.split())
            
            # Check if adding this sentence exceeds max size
            if current_length + sentence_length > self.max_chunk_size and current_sentences:
                # Create chunk from current sentences
                chunk_text = ' '.join(current_sentences)
                
                # Find positions in original text
                start_char = text.find(current_sentences[0])
                last_sentence = current_sentences[-1]
                end_char = text.find(last_sentence) + len(last_sentence)
                
                chunk = Chunk(
                    chunk_id=f"{doc_id}_chunk_{chunk_index:04d}",
                    doc_id=doc_id,
                    text=chunk_text,
                    start_char=max(0, start_char),
                    end_char=min(len(text), end_char),
                    chunk_index=chunk_index,
                    metadata={
                        "sentence_count": len(current_sentences),
                        "token_count": current_length
                    }
                )
                chunks.append(chunk)
                chunk_index += 1
                
                # Start new chunk with overlap
                overlap_start = max(0, len(current_sentences) - self.overlap_sentences)
                current_sentences = current_sentences[overlap_start:]
                current_length = sum(len(s.split()) for s in current_sentences)
            
            current_sentences.append(sentence)
            current_length += sentence_length
            i += 1
        
        # Handle remaining sentences
        if current_sentences and current_length >= self.min_chunk_size:
            chunk_text = ' '.join(current_sentences)
            start_char = text.find(current_sentences[0])
            
            chunk = Chunk(
                chunk_id=f"{doc_id}_chunk_{chunk_index:04d}",
                doc_id=doc_id,
                text=chunk_text,
                start_char=max(0, start_char),
                end_char=len(text),
                chunk_index=chunk_index,
                metadata={
                    "sentence_count": len(current_sentences),
                    "token_count": current_length
                }
            )
            chunks.append(chunk)
        
        self.logger.info(
            f"Created {len(chunks)} sentence-aware chunks from document {doc_id}"
        )
        
        return chunks


# =============================================================================
# Document Chunker (Main Interface)
# =============================================================================

class DocumentChunker:
    """
    Main interface for chunking documents.
    
    Provides a unified API for chunking documents using various strategies.
    
    Usage:
        chunker = DocumentChunker(chunk_size=400, chunk_overlap=50)
        chunks = chunker.chunk_document(document)
        # or
        all_chunks = chunker.chunk_documents(documents)
    """
    
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        min_chunk_size: int = 50,
        strategy: str = "fixed",
        tokenizer_type: str = "simple"
    ):
        """
        Initialize the document chunker.
        
        Args:
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum valid chunk size
            strategy: Chunking strategy ("fixed" or "sentence")
            tokenizer_type: Type of tokenizer ("simple" or "character")
        """
        self.logger = logging.getLogger("RAG-IR.DocumentChunker")
        
        # Initialize appropriate chunker
        if strategy == "fixed":
            self.chunker = FixedSizeChunker(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                min_chunk_size=min_chunk_size,
                tokenizer_type=tokenizer_type
            )
        elif strategy == "sentence":
            self.chunker = SentenceChunker(
                max_chunk_size=chunk_size,
                min_chunk_size=min_chunk_size,
                overlap_sentences=max(1, chunk_overlap // 20)  # Approximate
            )
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
        
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_document(self, document: Document) -> List[Chunk]:
        """
        Chunk a single document.
        
        Args:
            document: Document object to chunk
            
        Returns:
            List of Chunk objects
        """
        chunks = self.chunker.chunk(document.content, document.doc_id)
        
        # Add document metadata to chunks
        for chunk in chunks:
            chunk.metadata.update({
                "source_file": document.filename,
                "file_type": document.file_type,
                "doc_pages": document.num_pages
            })
        
        return chunks
    
    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """
        Chunk multiple documents.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of all Chunk objects
        """
        all_chunks = []
        
        for document in documents:
            chunks = self.chunk_document(document)
            all_chunks.extend(chunks)
        
        self.logger.info(
            f"Created {len(all_chunks)} total chunks from {len(documents)} documents"
        )
        
        return all_chunks
    
    def chunk_text(self, text: str, doc_id: str = "unknown") -> List[Chunk]:
        """
        Chunk raw text without a Document object.
        
        Args:
            text: Text to chunk
            doc_id: Optional document ID
            
        Returns:
            List of Chunk objects
        """
        return self.chunker.chunk(text, doc_id)


# =============================================================================
# Utility Functions
# =============================================================================

def estimate_chunks(
    text_length: int,
    chunk_size: int = 400,
    chunk_overlap: int = 50
) -> int:
    """
    Estimate the number of chunks for a given text length.
    
    Args:
        text_length: Length of text (in tokens/words)
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        
    Returns:
        Estimated number of chunks
    """
    if text_length <= chunk_size:
        return 1
    
    step_size = chunk_size - chunk_overlap
    return max(1, (text_length - chunk_overlap) // step_size + 1)


def get_chunk_statistics(chunks: List[Chunk]) -> Dict:
    """
    Compute statistics for a list of chunks.
    
    Args:
        chunks: List of Chunk objects
        
    Returns:
        Dictionary of statistics
    """
    if not chunks:
        return {"count": 0}
    
    lengths = [len(chunk.text) for chunk in chunks]
    token_counts = [chunk.metadata.get("token_count", len(chunk.text.split())) for chunk in chunks]
    
    return {
        "count": len(chunks),
        "total_chars": sum(lengths),
        "avg_chars": sum(lengths) / len(chunks),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "total_tokens": sum(token_counts),
        "avg_tokens": sum(token_counts) / len(chunks),
        "unique_docs": len(set(chunk.doc_id for chunk in chunks))
    }


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    import sys
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Test chunking
    sample_text = """
    Information retrieval (IR) is the process of obtaining relevant information 
    from a large repository of information. The process begins when a user enters 
    a query into the system. Queries are formal statements of information needs.
    
    In information retrieval, the primary goal is to find documents that are 
    relevant to the user's information need. This is typically done by comparing 
    the query representation with document representations.
    
    Modern IR systems use various techniques including keyword matching, 
    vector space models, and neural approaches. The vector space model represents 
    documents and queries as vectors in a high-dimensional space.
    
    Neural information retrieval has gained significant attention in recent years.
    Dense retrieval methods use neural networks to create dense vector representations
    of documents and queries. These representations capture semantic meaning beyond
    simple keyword matching.
    """ * 3  # Repeat to make longer
    
    print("Testing DocumentChunker:")
    print("-" * 50)
    
    # Test fixed-size chunking
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=20, strategy="fixed")
    chunks = chunker.chunk_text(sample_text, doc_id="test_doc")
    
    print(f"\nFixed-size chunking: {len(chunks)} chunks")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i}: {chunk}")
    
    # Print statistics
    stats = get_chunk_statistics(chunks)
    print(f"\nStatistics: {stats}")
