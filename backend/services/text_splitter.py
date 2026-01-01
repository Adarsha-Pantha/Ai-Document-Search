"""
Text Splitting Service
Handles text chunking using LangChain
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
import os


class TextSplitterService:
    """Service for splitting text into chunks."""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize the text splitter.
        
        Args:
            chunk_size: Size of each chunk (default from env or 1000)
            chunk_overlap: Overlap between chunks (default from env or 200)
        """
        self.chunk_size = chunk_size or int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = chunk_overlap or int(os.getenv("CHUNK_OVERLAP", "200"))
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
        )
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks.
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        try:
            chunks = self.splitter.split_text(text)
            return chunks
        except Exception as e:
            raise Exception(f"Error splitting text: {str(e)}")
    
    def split_documents(self, text: str, metadata: dict = None) -> List[dict]:
        """
        Split text into chunks with metadata.
        
        Args:
            text: Text to split
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of dictionaries with 'text' and 'metadata' keys
        """
        try:
            chunks = self.split_text(text)
            documents = []
            
            for i, chunk in enumerate(chunks):
                doc_metadata = metadata.copy() if metadata else {}
                doc_metadata.update({
                    "chunk_index": i,
                    "chunk_size": len(chunk)
                })
                doc = {
                    "text": chunk,
                    "metadata": doc_metadata
                }
                documents.append(doc)
            
            return documents
        except Exception as e:
            raise Exception(f"Error splitting documents: {str(e)}")

