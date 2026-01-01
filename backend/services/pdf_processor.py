"""
PDF Processing Service
Handles PDF text extraction
"""
from typing import List
from pypdf import PdfReader
import os


class PDFProcessor:
    """Service for extracting text from PDF files."""
    
    def extract_text(self, file_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Extracted text as a string
        """
        try:
            reader = PdfReader(file_path)
            text = ""
            
            for page in reader.pages:
                text += page.extract_text() + "\n"
            
            return text.strip()
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def get_page_count(self, file_path: str) -> int:
        """Get the number of pages in the PDF."""
        try:
            reader = PdfReader(file_path)
            return len(reader.pages)
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")

