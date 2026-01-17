"""
Data Loader Module for Hybrid RAG Information Retrieval System.

This module handles document loading and text extraction from various file formats:
- PDF files (.pdf)
- Text files (.txt)
- Word documents (.docx)

The module provides a unified interface for loading documents regardless of format,
with metadata preservation and error handling.

Author: RAG-IR System
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Generator
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class Document:
    """
    Represents a loaded document with its content and metadata.
    
    Attributes:
        doc_id: Unique identifier for the document
        filename: Original filename
        filepath: Full path to the document
        content: Extracted text content
        file_type: Type of file (pdf, txt, docx)
        num_pages: Number of pages (for PDF) or sections
        metadata: Additional metadata dictionary
    """
    doc_id: str
    filename: str
    filepath: str
    content: str
    file_type: str
    num_pages: int = 1
    metadata: Dict = field(default_factory=dict)
    
    def __repr__(self) -> str:
        return f"Document(id={self.doc_id}, file={self.filename}, pages={self.num_pages})"


# =============================================================================
# Abstract Base Loader
# =============================================================================

class BaseLoader(ABC):
    """Abstract base class for document loaders."""
    
    @abstractmethod
    def load(self, filepath: str) -> Tuple[str, int, Dict]:
        """
        Load and extract text from a document.
        
        Args:
            filepath: Path to the document file
            
        Returns:
            Tuple of (extracted_text, num_pages, metadata)
        """
        pass
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean extracted text by removing excessive whitespace and artifacts.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Replace multiple whitespace with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Remove control characters except newlines
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Normalize line breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text


# =============================================================================
# PDF Loader
# =============================================================================

class PDFLoader(BaseLoader):
    """
    Loader for PDF documents using PyMuPDF (fitz).
    
    PyMuPDF is chosen for its speed and accuracy in text extraction,
    as well as its ability to handle complex PDF structures.
    """
    
    def __init__(self):
        self.logger = logging.getLogger("RAG-IR.PDFLoader")
    
    def load(self, filepath: str) -> Tuple[str, int, Dict]:
        """
        Extract text from a PDF file.
        
        Args:
            filepath: Path to the PDF file
            
        Returns:
            Tuple of (extracted_text, num_pages, metadata)
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            self.logger.error("PyMuPDF not installed. Run: pip install pymupdf")
            raise ImportError("PyMuPDF required for PDF loading")
        
        self.logger.info(f"Loading PDF: {filepath}")
        
        text_content = []
        metadata = {}
        
        try:
            doc = fitz.open(filepath)
            num_pages = len(doc)
            
            # Extract metadata
            metadata = {
                "title": doc.metadata.get("title", ""),
                "author": doc.metadata.get("author", ""),
                "subject": doc.metadata.get("subject", ""),
                "creator": doc.metadata.get("creator", ""),
                "page_count": num_pages
            }
            
            # Extract text from each page
            for page_num, page in enumerate(doc):
                page_text = page.get_text("text")
                if page_text.strip():
                    # Add page marker for reference
                    text_content.append(f"[Page {page_num + 1}]\n{page_text}")
            
            doc.close()
            
            full_text = "\n\n".join(text_content)
            full_text = self.clean_text(full_text)
            
            self.logger.info(f"Extracted {len(full_text)} characters from {num_pages} pages")
            
            return full_text, num_pages, metadata
            
        except Exception as e:
            self.logger.error(f"Error loading PDF {filepath}: {str(e)}")
            raise


# =============================================================================
# Text File Loader
# =============================================================================

class TextLoader(BaseLoader):
    """
    Loader for plain text files (.txt).
    
    Supports multiple encodings with automatic detection fallback.
    """
    
    def __init__(self):
        self.logger = logging.getLogger("RAG-IR.TextLoader")
        self.encodings = ['utf-8', 'utf-16', 'latin-1', 'cp1252', 'ascii']
    
    def load(self, filepath: str) -> Tuple[str, int, Dict]:
        """
        Extract text from a text file.
        
        Args:
            filepath: Path to the text file
            
        Returns:
            Tuple of (extracted_text, num_sections, metadata)
        """
        self.logger.info(f"Loading text file: {filepath}")
        
        content = None
        used_encoding = None
        
        # Try different encodings
        for encoding in self.encodings:
            try:
                with open(filepath, 'r', encoding=encoding) as f:
                    content = f.read()
                used_encoding = encoding
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
        
        if content is None:
            raise ValueError(f"Could not decode file {filepath} with any supported encoding")
        
        # Clean the text
        content = self.clean_text(content)
        
        # Count sections (paragraphs) as pseudo-pages
        sections = [s for s in content.split('\n\n') if s.strip()]
        num_sections = max(1, len(sections))
        
        metadata = {
            "encoding": used_encoding,
            "section_count": num_sections,
            "char_count": len(content)
        }
        
        self.logger.info(f"Extracted {len(content)} characters from {num_sections} sections")
        
        return content, num_sections, metadata


# =============================================================================
# DOCX Loader
# =============================================================================

class DOCXLoader(BaseLoader):
    """
    Loader for Microsoft Word documents (.docx).
    
    Uses python-docx library for extraction with paragraph structure preservation.
    """
    
    def __init__(self):
        self.logger = logging.getLogger("RAG-IR.DOCXLoader")
    
    def load(self, filepath: str) -> Tuple[str, int, Dict]:
        """
        Extract text from a DOCX file.
        
        Args:
            filepath: Path to the DOCX file
            
        Returns:
            Tuple of (extracted_text, num_paragraphs, metadata)
        """
        try:
            from docx import Document as DocxDocument
        except ImportError:
            self.logger.error("python-docx not installed. Run: pip install python-docx")
            raise ImportError("python-docx required for DOCX loading")
        
        self.logger.info(f"Loading DOCX: {filepath}")
        
        try:
            doc = DocxDocument(filepath)
            
            # Extract paragraphs
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        paragraphs.append(row_text)
            
            full_text = '\n\n'.join(paragraphs)
            full_text = self.clean_text(full_text)
            
            # Extract core properties as metadata
            metadata = {
                "paragraph_count": len(paragraphs),
                "table_count": len(doc.tables),
                "char_count": len(full_text)
            }
            
            # Try to get document properties
            try:
                core_props = doc.core_properties
                metadata.update({
                    "title": core_props.title or "",
                    "author": core_props.author or "",
                    "subject": core_props.subject or ""
                })
            except Exception:
                pass
            
            self.logger.info(f"Extracted {len(full_text)} characters from {len(paragraphs)} paragraphs")
            
            return full_text, len(paragraphs), metadata
            
        except Exception as e:
            self.logger.error(f"Error loading DOCX {filepath}: {str(e)}")
            raise


# =============================================================================
# Document Loader Factory
# =============================================================================

class DocumentLoader:
    """
    Factory class for loading documents of various formats.
    
    Automatically selects the appropriate loader based on file extension
    and provides a unified interface for document loading.
    
    Usage:
        loader = DocumentLoader()
        documents = loader.load_directory("/path/to/documents")
        # or
        document = loader.load_file("/path/to/file.pdf")
    """
    
    # Mapping of file extensions to loader classes
    LOADER_MAP = {
        '.pdf': PDFLoader,
        '.txt': TextLoader,
        '.docx': DOCXLoader,
    }
    
    # Supported file extensions
    SUPPORTED_EXTENSIONS = set(LOADER_MAP.keys())
    
    def __init__(self):
        self.logger = logging.getLogger("RAG-IR.DocumentLoader")
        self._loaders = {}
    
    def _get_loader(self, extension: str) -> BaseLoader:
        """
        Get or create a loader instance for the given extension.
        
        Args:
            extension: File extension (e.g., '.pdf')
            
        Returns:
            Loader instance
        """
        if extension not in self._loaders:
            if extension not in self.LOADER_MAP:
                raise ValueError(f"Unsupported file type: {extension}")
            self._loaders[extension] = self.LOADER_MAP[extension]()
        return self._loaders[extension]
    
    def load_file(self, filepath: str, doc_id: Optional[str] = None) -> Document:
        """
        Load a single document file.
        
        Args:
            filepath: Path to the document
            doc_id: Optional document ID (auto-generated if not provided)
            
        Returns:
            Document object with extracted content
        """
        filepath = os.path.abspath(filepath)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        # Get file extension
        extension = os.path.splitext(filepath)[1].lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported: {self.SUPPORTED_EXTENSIONS}"
            )
        
        # Generate document ID if not provided
        if doc_id is None:
            doc_id = f"doc_{hash(filepath) % 10000:04d}"
        
        # Load document using appropriate loader
        loader = self._get_loader(extension)
        content, num_pages, metadata = loader.load(filepath)
        
        # Create Document object
        document = Document(
            doc_id=doc_id,
            filename=os.path.basename(filepath),
            filepath=filepath,
            content=content,
            file_type=extension[1:],  # Remove the dot
            num_pages=num_pages,
            metadata=metadata
        )
        
        return document
    
    def load_directory(
        self,
        directory: str,
        recursive: bool = False
    ) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of Document objects
        """
        directory = os.path.abspath(directory)
        
        if not os.path.isdir(directory):
            raise NotADirectoryError(f"Not a directory: {directory}")
        
        self.logger.info(f"Loading documents from: {directory}")
        
        documents = []
        doc_counter = 0
        
        # Get all files
        if recursive:
            pattern = Path(directory).rglob("*")
        else:
            pattern = Path(directory).glob("*")
        
        for filepath in pattern:
            if filepath.is_file():
                extension = filepath.suffix.lower()
                if extension in self.SUPPORTED_EXTENSIONS:
                    try:
                        doc_id = f"doc_{doc_counter:04d}"
                        document = self.load_file(str(filepath), doc_id)
                        documents.append(document)
                        doc_counter += 1
                        self.logger.info(f"Loaded: {filepath.name}")
                    except Exception as e:
                        self.logger.warning(f"Failed to load {filepath}: {str(e)}")
        
        self.logger.info(f"Loaded {len(documents)} documents from {directory}")
        
        return documents
    
    def load_files(self, filepaths: List[str]) -> List[Document]:
        """
        Load multiple documents from a list of file paths.
        
        Args:
            filepaths: List of file paths
            
        Returns:
            List of Document objects
        """
        documents = []
        
        for i, filepath in enumerate(filepaths):
            try:
                doc_id = f"doc_{i:04d}"
                document = self.load_file(filepath, doc_id)
                documents.append(document)
            except Exception as e:
                self.logger.warning(f"Failed to load {filepath}: {str(e)}")
        
        return documents


# =============================================================================
# Utility Functions
# =============================================================================

def get_supported_extensions() -> List[str]:
    """Return list of supported file extensions."""
    return list(DocumentLoader.SUPPORTED_EXTENSIONS)


def is_supported_file(filepath: str) -> bool:
    """Check if a file is of a supported type."""
    extension = os.path.splitext(filepath)[1].lower()
    return extension in DocumentLoader.SUPPORTED_EXTENSIONS


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    import sys
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Test with command line argument
    if len(sys.argv) > 1:
        loader = DocumentLoader()
        
        path = sys.argv[1]
        
        if os.path.isfile(path):
            doc = loader.load_file(path)
            print(f"\nLoaded document: {doc}")
            print(f"Content preview: {doc.content[:500]}...")
        elif os.path.isdir(path):
            docs = loader.load_directory(path)
            print(f"\nLoaded {len(docs)} documents:")
            for doc in docs:
                print(f"  - {doc}")
    else:
        print("Usage: python data_loader.py <file_or_directory>")
        print(f"Supported formats: {get_supported_extensions()}")
