"""
Streamlit Application for Hybrid RAG Information Retrieval System.

This module provides a web-based user interface for:
1. Document upload and management
2. Index building and persistence
3. Interactive querying with hybrid retrieval
4. Visualization of retrieval scores and generated answers

Usage:
    streamlit run app.py

Author: RAG-IR System
"""

import os
import sys
import time
import logging
import tempfile
from pathlib import Path
from typing import List, Optional

import streamlit as st

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data_loader import DocumentLoader, Document, get_supported_extensions
from chunker import DocumentChunker, get_chunk_statistics
from retriever import HybridRetriever
from rag_generator import RAGGenerator, RAGPipeline


# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Hybrid RAG IR System",
    page_icon="mag_right",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# Session State Initialization
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    if 'config' not in st.session_state:
        st.session_state.config = Config()
    
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    
    if 'generator' not in st.session_state:
        st.session_state.generator = None
    
    if 'documents' not in st.session_state:
        st.session_state.documents = []
    
    if 'is_indexed' not in st.session_state:
        st.session_state.is_indexed = False
    
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []


# =============================================================================
# Utility Functions
# =============================================================================

@st.cache_resource
def load_retriever(config: Config) -> HybridRetriever:
    """Load and cache the retriever."""
    return HybridRetriever(config)


@st.cache_resource
def load_generator(config: Config) -> RAGGenerator:
    """Load and cache the generator."""
    return RAGGenerator(config)


def save_uploaded_files(uploaded_files) -> List[str]:
    """Save uploaded files to temporary directory and return paths."""
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    
    for uploaded_file in uploaded_files:
        file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        file_paths.append(file_path)
    
    return file_paths


# =============================================================================
# Sidebar Components
# =============================================================================

def render_sidebar():
    """Render the sidebar with configuration options."""
    st.sidebar.title("Configuration")
    
    # Model Settings
    st.sidebar.header("Model Settings")
    
    embedding_model = st.sidebar.selectbox(
        "Embedding Model",
        options=[
            "BAAI/bge-small-en-v1.5",
            "sentence-transformers/all-MiniLM-L6-v2"
        ],
        index=0,
        help="Model for generating dense embeddings"
    )
    
    generator_model = st.sidebar.selectbox(
        "Generator Model",
        options=[
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        ],
        index=0,
        help="LLM for answer generation (TinyLlama 1.1B - open access)"
    )
    
    # Chunking Settings
    st.sidebar.header("Chunking Settings")
    
    chunk_size = st.sidebar.slider(
        "Chunk Size (tokens)",
        min_value=100,
        max_value=1000,
        value=400,
        step=50,
        help="Target size for each text chunk"
    )
    
    chunk_overlap = st.sidebar.slider(
        "Chunk Overlap (tokens)",
        min_value=0,
        max_value=200,
        value=50,
        step=10,
        help="Overlap between consecutive chunks"
    )
    
    # Retrieval Settings
    st.sidebar.header("Retrieval Settings")
    
    alpha = st.sidebar.slider(
        "Hybrid Alpha",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Weight for dense scores (1-alpha for TF-IDF)"
    )
    
    top_k = st.sidebar.slider(
        "Top-K Results",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        help="Number of chunks to retrieve"
    )
    
    # Generation Settings
    st.sidebar.header("Generation Settings")
    
    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Generation temperature (lower = more deterministic)"
    )
    
    max_tokens = st.sidebar.slider(
        "Max New Tokens",
        min_value=64,
        max_value=1024,
        value=512,
        step=64,
        help="Maximum tokens to generate"
    )
    
    # Update config
    config = st.session_state.config
    config.model.embedding_model_name = embedding_model
    config.model.generator_model_name = generator_model
    config.chunk.chunk_size = chunk_size
    config.chunk.chunk_overlap = chunk_overlap
    config.retrieval.alpha = alpha
    config.retrieval.top_k = top_k
    config.generation.temperature = temperature
    config.generation.max_new_tokens = max_tokens
    
    # Index Status
    st.sidebar.header("Index Status")
    
    if st.session_state.is_indexed:
        st.sidebar.success("Index Ready")
        stats = st.session_state.retriever.get_statistics()
        st.sidebar.metric("Documents", stats['num_documents'])
        st.sidebar.metric("Chunks", stats['num_chunks'])
    else:
        st.sidebar.warning("No Index Built")
    
    return config


# =============================================================================
# Main Content Components
# =============================================================================

def render_document_upload():
    """Render document upload section."""
    st.header("1. Document Upload")
    
    uploaded_files = st.file_uploader(
        "Upload documents (PDF, TXT, DOCX)",
        type=['pdf', 'txt', 'docx'],
        accept_multiple_files=True,
        help="Upload documents to index for retrieval"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        if uploaded_files:
            st.info(f"Selected {len(uploaded_files)} file(s)")
            for f in uploaded_files:
                st.write(f"- {f.name} ({f.size / 1024:.1f} KB)")
    
    with col2:
        if uploaded_files and st.button("Build Index", type="primary"):
            with st.spinner("Processing documents..."):
                try:
                    # Save uploaded files
                    file_paths = save_uploaded_files(uploaded_files)
                    
                    # Initialize retriever
                    config = st.session_state.config
                    retriever = HybridRetriever(config)
                    
                    # Load documents
                    progress_bar = st.progress(0, text="Loading documents...")
                    documents = []
                    for i, path in enumerate(file_paths):
                        doc = retriever.document_loader.load_file(path)
                        documents.append(doc)
                        progress_bar.progress(
                            (i + 1) / len(file_paths) / 2,
                            text=f"Loading: {os.path.basename(path)}"
                        )
                    
                    # Index documents
                    progress_bar.progress(0.5, text="Building indexes...")
                    retriever.index_documents(documents, show_progress=False)
                    
                    progress_bar.progress(1.0, text="Complete!")
                    
                    # Update session state
                    st.session_state.retriever = retriever
                    st.session_state.documents = documents
                    st.session_state.is_indexed = True
                    
                    st.success(f"Indexed {len(documents)} documents with {len(retriever.chunks)} chunks")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error building index: {str(e)}")
    
    # Show indexed documents
    if st.session_state.documents:
        with st.expander("View Indexed Documents"):
            for doc in st.session_state.documents:
                st.write(f"**{doc.filename}** - {doc.num_pages} pages, {len(doc.content)} chars")


def render_query_interface():
    """Render query interface section."""
    st.header("2. Query Interface")
    
    if not st.session_state.is_indexed:
        st.warning("Please upload and index documents first.")
        return
    
    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="What is the main topic of the documents?",
        help="Ask a question about the indexed documents"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        search_button = st.button("Search", type="primary", disabled=not query)
    
    with col2:
        generate_button = st.button(
            "Search + Generate",
            type="secondary",
            disabled=not query,
            help="Retrieve and generate answer using LLM"
        )
    
    # Perform search
    if search_button and query:
        with st.spinner("Searching..."):
            perform_search(query, generate_answer=False)
    
    if generate_button and query:
        with st.spinner("Searching and generating answer..."):
            perform_search(query, generate_answer=True)


def perform_search(query: str, generate_answer: bool = False):
    """Perform search and optionally generate answer."""
    retriever = st.session_state.retriever
    config = st.session_state.config
    
    # Retrieve
    start_time = time.time()
    result = retriever.search(
        query,
        top_k=config.retrieval.top_k,
        alpha=config.retrieval.alpha
    )
    retrieval_time = time.time() - start_time
    
    # Display results
    st.subheader("Retrieved Chunks")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Results Found", len(result.results))
    with col2:
        st.metric("Retrieval Time", f"{retrieval_time:.3f}s")
    with col3:
        st.metric("Alpha Used", f"{result.alpha:.1f}")
    
    # Results table
    if result.results:
        for i, r in enumerate(result.results):
            with st.expander(
                f"**Chunk {i+1}**: {r.chunk_id} (Hybrid: {r.hybrid_score:.4f})",
                expanded=(i == 0)
            ):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Dense Score", f"{r.dense_score:.4f}")
                with col2:
                    st.metric("TF-IDF Score", f"{r.tfidf_score:.4f}")
                with col3:
                    st.metric("Hybrid Score", f"{r.hybrid_score:.4f}")
                
                st.markdown("**Text:**")
                st.markdown(f"> {r.text}")
                
                if r.metadata:
                    st.markdown("**Metadata:**")
                    st.json(r.metadata)
    else:
        st.info("No relevant chunks found.")
    
    # Generate answer if requested
    if generate_answer and result.results:
        st.subheader("Generated Answer")
        
        try:
            # Initialize generator if needed
            if st.session_state.generator is None:
                with st.spinner("Loading language model..."):
                    st.session_state.generator = RAGGenerator(config)
            
            generator = st.session_state.generator
            
            # Generate
            gen_start = time.time()
            gen_result = generator.generate(query, result)
            gen_time = time.time() - gen_start
            
            # Display answer
            st.markdown("**Answer:**")
            st.markdown(gen_result.answer)
            
            st.caption(f"Generation time: {gen_time:.2f}s | Model: {config.model.generator_model_name}")
            
            # Store in history
            st.session_state.query_history.append({
                'query': query,
                'answer': gen_result.answer,
                'num_chunks': len(result.results),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            })
            
        except Exception as e:
            st.error(f"Error generating answer: {str(e)}")
            st.info("Make sure the model is downloaded and you have sufficient memory.")


def render_analysis_section():
    """Render analysis and statistics section."""
    st.header("3. Analysis")
    
    if not st.session_state.is_indexed:
        st.info("Index documents to see analysis.")
        return
    
    retriever = st.session_state.retriever
    
    tab1, tab2, tab3 = st.tabs(["Index Statistics", "Query History", "Score Comparison"])
    
    with tab1:
        stats = retriever.get_statistics()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("TF-IDF Index")
            if 'tfidf_index' in stats:
                tfidf_stats = stats['tfidf_index']
                st.write(f"- Vocabulary Size: {tfidf_stats.get('vocabulary_size', 'N/A')}")
                st.write(f"- Matrix Shape: {tfidf_stats.get('matrix_shape', 'N/A')}")
                st.write(f"- Sparsity: {tfidf_stats.get('sparsity', 0):.4f}")
        
        with col2:
            st.subheader("Dense Index")
            if 'dense_index' in stats:
                dense_stats = stats['dense_index']
                st.write(f"- Vectors: {dense_stats.get('num_vectors', 'N/A')}")
                st.write(f"- Embedding Dim: {dense_stats.get('embedding_dim', 'N/A')}")
                st.write(f"- Index Type: {dense_stats.get('index_type', 'N/A')}")
    
    with tab2:
        if st.session_state.query_history:
            for i, item in enumerate(reversed(st.session_state.query_history[-10:])):
                with st.expander(f"Q: {item['query'][:50]}...", expanded=(i == 0)):
                    st.write(f"**Time:** {item['timestamp']}")
                    st.write(f"**Chunks Retrieved:** {item['num_chunks']}")
                    st.write(f"**Answer:** {item['answer']}")
        else:
            st.info("No queries yet. Try searching for something!")
    
    with tab3:
        st.subheader("Compare Retrieval Methods")
        
        compare_query = st.text_input(
            "Query for comparison:",
            key="compare_query",
            placeholder="Enter a query to compare TF-IDF vs Dense retrieval"
        )
        
        if compare_query and st.button("Compare"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**TF-IDF Only (alpha=0)**")
                tfidf_results = retriever.search(compare_query, top_k=5, alpha=0.0)
                for r in tfidf_results.results:
                    st.write(f"- {r.chunk_id}: {r.tfidf_score:.4f}")
            
            with col2:
                st.markdown("**Dense Only (alpha=1)**")
                dense_results = retriever.search(compare_query, top_k=5, alpha=1.0)
                for r in dense_results.results:
                    st.write(f"- {r.chunk_id}: {r.dense_score:.4f}")
            
            with col3:
                st.markdown("**Hybrid (alpha=0.5)**")
                hybrid_results = retriever.search(compare_query, top_k=5, alpha=0.5)
                for r in hybrid_results.results:
                    st.write(f"- {r.chunk_id}: {r.hybrid_score:.4f}")


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application entry point."""
    # Initialize session state
    init_session_state()
    
    # Render sidebar
    config = render_sidebar()
    
    # Main content
    st.title("Hybrid RAG Information Retrieval System")
    
    st.markdown("""
    This system combines **TF-IDF sparse retrieval** with **dense embedding retrieval** 
    for improved document search and question answering.
    
    **Hybrid Score Formula:**
    ```
    FinalScore = alpha * DenseScore + (1 - alpha) * TFIDFScore
    ```
    """)
    
    # Render main sections
    render_document_upload()
    st.divider()
    render_query_interface()
    st.divider()
    render_analysis_section()
    
    # Footer
    st.divider()
    st.caption(
        "Hybrid RAG IR System | "
        f"Embedding: {config.model.embedding_model_name} | "
        f"Generator: {config.model.generator_model_name}"
    )


if __name__ == "__main__":
    main()
