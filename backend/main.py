from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os
from dotenv import load_dotenv

from services.document_manager import DocumentManager
from services.rag_service import RAGService
from services.embedding_service import EmbeddingService
from services.vector_store import VectorStore

load_dotenv()

app = FastAPI(title="AI Document Search API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
document_manager = DocumentManager()
embedding_service = EmbeddingService()
vector_store = VectorStore()
rag_service = RAGService(embedding_service, vector_store)

# Request/Response models
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

class UploadResponse(BaseModel):
    success: bool
    message: str
    document_id: Optional[str] = None

@app.get("/")
async def root():
    return {"message": "AI Document Search API"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a PDF document.
    """
    try:
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        # Read file content
        file_content = await file.read()
        
        # Save file
        file_path = document_manager.save_uploaded_file(file_content, file.filename)
        
        # Process document: extract, chunk, embed, store
        result = document_manager.process_document(file_path, file.filename)
        
        return UploadResponse(
            success=True,
            message=f"Document processed successfully. Created {result['chunk_count']} chunks from {result['page_count']} pages.",
            document_id=result["document_id"]
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the document using RAG (Retrieval Augmented Generation).
    """
    try:
        if not request.message or not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        # Generate response using RAG
        response = rag_service.generate_response(request.message)
        
        return ChatResponse(response=response)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/documents")
async def list_documents():
    """List all processed documents."""
    try:
        documents = document_manager.list_documents()
        return {"documents": documents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

