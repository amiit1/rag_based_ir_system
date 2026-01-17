"""
RAG Generator Module for Hybrid RAG Information Retrieval System.

This module implements the generation component of the RAG pipeline using
small open-source language models. It takes retrieved context and generates
grounded answers.

The module supports:
1. Multiple small LLMs (Phi-2, Gemma-2B)
2. Streaming generation for better UX
3. Strict grounding to retrieved context
4. CPU-friendly inference

Author: RAG-IR System
"""

import logging
from typing import List, Dict, Optional, Generator, Any, Union
from dataclasses import dataclass

from config import Config, default_config
from hybrid_ranker import HybridSearchResult
from retriever import RetrievalResult


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class GenerationResult:
    """
    Result from RAG generation.
    
    Attributes:
        query: Original user query
        answer: Generated answer text
        context_chunks: Retrieved chunks used as context
        prompt: Full prompt sent to the model
        metadata: Additional generation metadata
    """
    query: str
    answer: str
    context_chunks: List[HybridSearchResult]
    prompt: str
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def is_grounded(self) -> bool:
        """Check if the answer indicates information was found."""
        not_found_phrases = [
            "information not found",
            "not found in the documents",
            "cannot find",
            "no information",
            "not mentioned"
        ]
        answer_lower = self.answer.lower()
        return not any(phrase in answer_lower for phrase in not_found_phrases)


# =============================================================================
# Prompt Templates
# =============================================================================

class PromptTemplate:
    """
    Prompt template manager for RAG generation.
    
    Provides templates optimized for different models and use cases.
    """
    
    # Default RAG template
    DEFAULT_TEMPLATE = """You are an information retrieval assistant.
Answer strictly from the provided context.
If the answer is not in the context, say: "Information not found in the documents."

Context:
{context}

Question:
{question}

Answer:"""
    
    # Template for Phi-2 model
    PHI2_TEMPLATE = """Instruct: You are a helpful assistant. Answer the question based only on the provided context. If the answer cannot be found in the context, respond with "Information not found in the documents."

Context:
{context}

Question: {question}

Output:"""
    
    # Template for Gemma models
    GEMMA_TEMPLATE = """<start_of_turn>user
You are an information retrieval assistant. Answer the following question using only the provided context. If the answer is not in the context, say "Information not found in the documents."

Context:
{context}

Question: {question}<end_of_turn>
<start_of_turn>model
"""
    
    # Template for TinyLlama models
    TINYLLAMA_TEMPLATE = """<|system|>
You are an information retrieval assistant. Answer strictly from the provided context. If the answer is not in the context, say "Information not found in the documents."</s>
<|user|>
Context:
{context}

Question: {question}</s>
<|assistant|>
"""
    
    @classmethod
    def get_template(cls, model_name: str) -> str:
        """
        Get the appropriate template for a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Prompt template string
        """
        model_lower = model_name.lower()
        
        if "phi" in model_lower:
            return cls.PHI2_TEMPLATE
        elif "gemma" in model_lower:
            return cls.GEMMA_TEMPLATE
        elif "tinyllama" in model_lower:
            return cls.TINYLLAMA_TEMPLATE
        else:
            return cls.DEFAULT_TEMPLATE
    
    @staticmethod
    def format_context(
        chunks: List[HybridSearchResult],
        max_chunks: int = 5,
        include_scores: bool = False
    ) -> str:
        """
        Format retrieved chunks into context string.
        
        Args:
            chunks: List of retrieved chunks
            max_chunks: Maximum number of chunks to include
            include_scores: Whether to include relevance scores
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, chunk in enumerate(chunks[:max_chunks]):
            if include_scores:
                header = f"[Source {i+1} (relevance: {chunk.hybrid_score:.2f})]"
            else:
                header = f"[Source {i+1}]"
            
            context_parts.append(f"{header}\n{chunk.text}")
        
        return "\n\n".join(context_parts)


# =============================================================================
# RAG Generator Implementation
# =============================================================================

class RAGGenerator:
    """
    RAG Generator using small open-source language models.
    
    This class handles:
    1. Model loading with memory optimization
    2. Prompt construction from retrieved context
    3. Answer generation with streaming support
    4. Grounding enforcement
    
    Parameters:
        config: Configuration object
        model_name: Override model name from config
        device: Device to use ("cpu" or "cuda")
    
    Usage:
        generator = RAGGenerator()
        result = generator.generate(query, retrieved_chunks)
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None
    ):
        """Initialize the RAG generator."""
        self.config = config or default_config
        self.logger = logging.getLogger("RAG-IR.RAGGenerator")
        
        # Model settings
        self.model_name = model_name or self.config.model.generator_model_name
        self.device = device or self.config.model.device
        
        # Generation settings
        self.max_new_tokens = self.config.generation.max_new_tokens
        self.temperature = self.config.generation.temperature
        self.top_p = self.config.generation.top_p
        self.top_k = self.config.generation.top_k
        self.repetition_penalty = self.config.generation.repetition_penalty
        self.use_streaming = self.config.generation.use_streaming
        
        # Get appropriate prompt template
        self.prompt_template = self.config.generation.prompt_template
        if self.prompt_template == default_config.generation.prompt_template:
            # Use model-specific template
            self.prompt_template = PromptTemplate.get_template(self.model_name)
        
        # Model and tokenizer (lazy loaded)
        self.model = None
        self.tokenizer = None
        self._is_loaded = False
        
        self.logger.info(
            f"Initialized RAGGenerator: model={self.model_name}, device={self.device}"
        )
    
    def _load_model(self, force_download: bool = False) -> None:
        """Lazy load the language model and tokenizer."""
        if self._is_loaded:
            return
        
        self.logger.info(f"Loading model: {self.model_name}")
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            # Determine dtype based on device
            if self.device == "cpu":
                dtype = torch.float32
            else:
                dtype = torch.float16
            
            # Load tokenizer with retry on corruption
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    force_download=force_download
                )
            except Exception as e:
                if "Consistency check failed" in str(e) and not force_download:
                    self.logger.warning("Corrupted cache detected, forcing re-download...")
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        self.model_name,
                        trust_remote_code=True,
                        force_download=True
                    )
                else:
                    raise
            
            # Ensure pad token is set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with memory optimization and retry on corruption
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=dtype,
                    device_map="auto" if self.device != "cpu" else None,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    force_download=force_download
                )
            except Exception as e:
                if "Consistency check failed" in str(e) and not force_download:
                    self.logger.warning("Corrupted model cache detected, forcing re-download...")
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        torch_dtype=dtype,
                        device_map="auto" if self.device != "cpu" else None,
                        trust_remote_code=True,
                        low_cpu_mem_usage=True,
                        force_download=True
                    )
                else:
                    raise
            
            if self.device == "cpu":
                self.model = self.model.to("cpu")
            
            self.model.eval()
            self._is_loaded = True
            
            self.logger.info(f"Model loaded successfully on {self.device}")
            
        except ImportError as e:
            self.logger.error(
                "transformers or torch not installed. "
                "Run: pip install transformers torch"
            )
            raise
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise
    
    def _construct_prompt(
        self,
        query: str,
        chunks: List[HybridSearchResult],
        max_context_chunks: int = 5
    ) -> str:
        """
        Construct the full prompt from query and context.
        
        Args:
            query: User query
            chunks: Retrieved chunks
            max_context_chunks: Maximum chunks to include
            
        Returns:
            Formatted prompt string
        """
        # Format context from chunks
        context = PromptTemplate.format_context(
            chunks,
            max_chunks=max_context_chunks,
            include_scores=False
        )
        
        # Fill in template
        prompt = self.prompt_template.format(
            context=context,
            question=query
        )
        
        return prompt
    
    def generate(
        self,
        query: str,
        retrieval_result: Union[RetrievalResult, List[HybridSearchResult]],
        max_context_chunks: int = 5,
        stream: Optional[bool] = None
    ) -> GenerationResult:
        """
        Generate an answer based on retrieved context.
        
        Args:
            query: User query
            retrieval_result: RetrievalResult or list of HybridSearchResult
            max_context_chunks: Maximum chunks to use as context
            stream: Override streaming setting
            
        Returns:
            GenerationResult with generated answer
        """
        self._load_model()
        
        # Extract chunks from result
        if isinstance(retrieval_result, RetrievalResult):
            chunks = retrieval_result.results
        else:
            chunks = retrieval_result
        
        # Handle empty context
        if not chunks:
            return GenerationResult(
                query=query,
                answer="Information not found in the documents. No relevant context was retrieved.",
                context_chunks=[],
                prompt="",
                metadata={"no_context": True}
            )
        
        # Construct prompt
        prompt = self._construct_prompt(query, chunks, max_context_chunks)
        
        # Generate answer
        use_streaming = stream if stream is not None else self.use_streaming
        
        if use_streaming:
            answer = self._generate_streaming(prompt)
        else:
            answer = self._generate_batch(prompt)
        
        return GenerationResult(
            query=query,
            answer=answer,
            context_chunks=chunks[:max_context_chunks],
            prompt=prompt,
            metadata={
                "model": self.model_name,
                "num_context_chunks": min(len(chunks), max_context_chunks),
                "temperature": self.temperature,
                "max_new_tokens": self.max_new_tokens
            }
        )
    
    def _generate_batch(self, prompt: str) -> str:
        """
        Generate answer in batch mode (non-streaming).
        
        Args:
            prompt: Full prompt string
            
        Returns:
            Generated answer text
        """
        import torch
        
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )
        
        if self.device != "cpu":
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode output
        generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Clean up answer
        answer = self._clean_answer(answer)
        
        return answer
    
    def _generate_streaming(self, prompt: str) -> str:
        """
        Generate answer with streaming (returns full text, streams internally).
        
        For true streaming to the user, use generate_stream() method.
        
        Args:
            prompt: Full prompt string
            
        Returns:
            Generated answer text
        """
        # For simplicity, use batch generation
        # True streaming would require a callback or generator pattern
        return self._generate_batch(prompt)
    
    def generate_stream(
        self,
        query: str,
        retrieval_result: Union[RetrievalResult, List[HybridSearchResult]],
        max_context_chunks: int = 5
    ) -> Generator[str, None, None]:
        """
        Generate answer with streaming output.
        
        Yields tokens as they are generated for real-time display.
        
        Args:
            query: User query
            retrieval_result: RetrievalResult or list of HybridSearchResult
            max_context_chunks: Maximum chunks to use as context
            
        Yields:
            Generated tokens one at a time
        """
        self._load_model()
        
        import torch
        from transformers import TextIteratorStreamer
        from threading import Thread
        
        # Extract chunks
        if isinstance(retrieval_result, RetrievalResult):
            chunks = retrieval_result.results
        else:
            chunks = retrieval_result
        
        if not chunks:
            yield "Information not found in the documents. No relevant context was retrieved."
            return
        
        # Construct prompt
        prompt = self._construct_prompt(query, chunks, max_context_chunks)
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )
        
        if self.device != "cpu":
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # Set up streamer
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )
        
        # Generation kwargs
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            do_sample=self.temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
            streamer=streamer
        )
        
        # Run generation in thread
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        # Yield tokens
        for token in streamer:
            yield token
        
        thread.join()
    
    def _clean_answer(self, answer: str) -> str:
        """
        Clean up generated answer.
        
        Args:
            answer: Raw generated text
            
        Returns:
            Cleaned answer
        """
        # Remove leading/trailing whitespace
        answer = answer.strip()
        
        # Remove common artifacts
        stop_sequences = [
            "<end_of_turn>",
            "</s>",
            "<|endoftext|>",
            "\n\nQuestion:",
            "\n\nContext:",
            "\nInstruct:",
            "\nOutput:"
        ]
        
        for seq in stop_sequences:
            if seq in answer:
                answer = answer.split(seq)[0]
        
        return answer.strip()
    
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._is_loaded
    
    def unload_model(self) -> None:
        """Unload the model to free memory."""
        if self._is_loaded:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            self._is_loaded = False
            
            # Force garbage collection
            import gc
            gc.collect()
            
            self.logger.info("Model unloaded")


# =============================================================================
# RAG Pipeline (Complete Pipeline)
# =============================================================================

class RAGPipeline:
    """
    Complete RAG pipeline combining retrieval and generation.
    
    This class provides an end-to-end interface for:
    1. Document indexing
    2. Hybrid retrieval
    3. Answer generation
    
    Parameters:
        config: Configuration object
        retriever: Optional pre-configured retriever
        generator: Optional pre-configured generator
    
    Usage:
        pipeline = RAGPipeline()
        pipeline.index_documents(documents)
        result = pipeline.query("What is information retrieval?")
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        retriever = None,
        generator: Optional[RAGGenerator] = None
    ):
        """Initialize the RAG pipeline."""
        self.config = config or default_config
        self.logger = logging.getLogger("RAG-IR.RAGPipeline")
        
        # Import here to avoid circular imports
        from retriever import HybridRetriever
        
        # Initialize components
        self.retriever = retriever or HybridRetriever(self.config)
        self.generator = generator or RAGGenerator(self.config)
        
        self.logger.info("RAG Pipeline initialized")
    
    def index_documents(self, documents_or_path, **kwargs) -> None:
        """
        Index documents for retrieval.
        
        Args:
            documents_or_path: List of Document objects or path to documents
            **kwargs: Additional arguments for indexing
        """
        from data_loader import Document
        
        if isinstance(documents_or_path, str):
            self.retriever.load_documents(documents_or_path)
            self.retriever.index_documents(**kwargs)
        elif isinstance(documents_or_path, list):
            self.retriever.index_documents(documents_or_path, **kwargs)
        else:
            raise ValueError("Provide either a path or list of documents")
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        max_context_chunks: int = 5,
        stream: bool = False
    ) -> GenerationResult:
        """
        Query the RAG system.
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
            alpha: Hybrid fusion weight
            max_context_chunks: Chunks to use for generation
            stream: Whether to use streaming generation
            
        Returns:
            GenerationResult with answer and context
        """
        # Retrieve relevant chunks
        retrieval_result = self.retriever.search(
            question,
            top_k=top_k,
            alpha=alpha
        )
        
        # Generate answer
        generation_result = self.generator.generate(
            question,
            retrieval_result,
            max_context_chunks=max_context_chunks,
            stream=stream
        )
        
        return generation_result
    
    def query_stream(
        self,
        question: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        max_context_chunks: int = 5
    ) -> Generator[str, None, None]:
        """
        Query with streaming generation.
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
            alpha: Hybrid fusion weight
            max_context_chunks: Chunks to use for generation
            
        Yields:
            Generated tokens
        """
        # Retrieve relevant chunks
        retrieval_result = self.retriever.search(
            question,
            top_k=top_k,
            alpha=alpha
        )
        
        # Stream generation
        yield from self.generator.generate_stream(
            question,
            retrieval_result,
            max_context_chunks=max_context_chunks
        )
    
    def save(self, index_dir: Optional[str] = None) -> None:
        """Save the retriever index."""
        self.retriever.save_index(index_dir)
    
    def load(self, index_dir: Optional[str] = None) -> None:
        """Load a saved retriever index."""
        self.retriever.load_index(index_dir)


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing RAGGenerator:")
    print("-" * 50)
    
    # Create mock retrieval results for testing
    mock_chunks = [
        HybridSearchResult(
            chunk_id="chunk_0",
            chunk_index=0,
            text="Information retrieval (IR) is the process of obtaining relevant information from a large repository. The primary goal is to find documents that match the user's information need.",
            hybrid_score=0.85,
            dense_score=0.9,
            tfidf_score=0.8
        ),
        HybridSearchResult(
            chunk_id="chunk_1",
            chunk_index=1,
            text="Modern IR systems use various techniques including keyword matching, vector space models, and neural approaches. TF-IDF and BM25 are popular sparse retrieval methods.",
            hybrid_score=0.75,
            dense_score=0.8,
            tfidf_score=0.7
        ),
    ]
    
    # Test prompt construction
    print("\nTesting Prompt Construction:")
    prompt = PromptTemplate.get_template("microsoft/phi-2")
    context = PromptTemplate.format_context(mock_chunks, max_chunks=2)
    full_prompt = prompt.format(context=context, question="What is information retrieval?")
    print(f"Prompt template for Phi-2:\n{full_prompt[:500]}...")
    
    # Note: Actual model loading and generation would require downloading the model
    print("\n[Model loading and generation skipped in test mode]")
    print("To test with actual model, ensure transformers and torch are installed.")
