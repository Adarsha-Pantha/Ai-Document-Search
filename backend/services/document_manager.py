"""
Document Manager Service
Handles document processing pipeline
"""
import os
import uuid
from pathlib import Path
from typing import Dict, Optional
from .pdf_processor import PDFProcessor
from .text_splitter import TextSplitterService
from .embedding_service import EmbeddingService
from .vector_store import VectorStore


class DocumentManager:
    """Service for managing document processing pipeline."""
    
    def __init__(self):
        """Initialize the document manager."""
        self.upload_dir = Path(os.getenv("UPLOAD_DIR", "./uploads"))
        self.upload_dir.mkdir(exist_ok=True)
        
        self.pdf_processor = PDFProcessor()
        self.text_splitter = TextSplitterService()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        
        self.documents = {}  # Store document metadata
    
    def process_document(self, file_path: str, filename: str) -> Dict:
        """
        Process a PDF document: extract, chunk, embed, and store.
        
        Args:
            file_path: Path to the uploaded PDF file
            filename: Original filename
            
        Returns:
            Dictionary with document_id and processing info
        """
        try:
            # Generate document ID
            document_id = str(uuid.uuid4())
            
            # Step 1: Extract text from PDF
            text = self.pdf_processor.extract_text(file_path)
            
            if not text or not text.strip():
                raise Exception("No text could be extracted from the PDF")
            
            # Step 2: Split into chunks
            metadata = {
                "document_id": document_id,
                "filename": filename,
                "page_count": self.pdf_processor.get_page_count(file_path)
            }
            
            documents = self.text_splitter.split_documents(text, metadata)
            
            # Step 3: Generate embeddings
            texts = [doc["text"] for doc in documents]
            embeddings = self.embedding_service.generate_embeddings(texts)
            
            # Step 4: Store in vector database
            metadata_list = [doc["metadata"] for doc in documents]
            vector_ids = self.vector_store.add_vectors(
                embeddings,
                texts,
                metadata_list
            )
            
            # Store document metadata
            self.documents[document_id] = {
                "id": document_id,
                "filename": filename,
                "file_path": file_path,
                "chunk_count": len(documents),
                "vector_ids": vector_ids,
                "page_count": metadata["page_count"]
            }
            
            return {
                "document_id": document_id,
                "chunk_count": len(documents),
                "page_count": metadata["page_count"],
                "status": "processed"
            }
        except Exception as e:
            raise Exception(f"Error processing document: {str(e)}")
    
    def save_uploaded_file(self, file_content: bytes, filename: str) -> str:
        """
        Save uploaded file to disk.
        
        Args:
            file_content: File content as bytes
            filename: Original filename
            
        Returns:
            Path to saved file
        """
        file_id = str(uuid.uuid4())
        file_extension = Path(filename).suffix
        saved_filename = f"{file_id}{file_extension}"
        file_path = self.upload_dir / saved_filename
        
        with open(file_path, "wb") as f:
            f.write(file_content)
        
        return str(file_path)
    
    def get_document(self, document_id: str) -> Optional[Dict]:
        """Get document metadata by ID."""
        return self.documents.get(document_id)
    
    def list_documents(self) -> list:
        """List all processed documents."""
        return list(self.documents.values())

