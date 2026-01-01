"""
Vector Store Service
Handles vector database operations (FAISS and Pinecone)
"""
from typing import List, Dict, Optional
import os
import pickle
import uuid
from pathlib import Path

try:
    import faiss
    import numpy as np
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from pinecone import Pinecone
    try:
        from pinecone import ServerlessSpec
    except (ImportError, AttributeError):
        # Newer versions might have different spec classes
        ServerlessSpec = None
    PINECONE_AVAILABLE = True
except (ImportError, Exception):
    # Catch Exception because old pinecone-client raises Exception on import
    PINECONE_AVAILABLE = False
    Pinecone = None
    ServerlessSpec = None


class VectorStore:
    """Service for managing vector database operations."""
    
    def __init__(self):
        """Initialize the vector store (FAISS or Pinecone)."""
        self.use_faiss = os.getenv("USE_FAISS", "true").lower() == "true"
        self.index = None
        self.metadata_store = {}  # Maps vector_id to {text, metadata}
        self.id_to_index = {}  # Maps vector_id to FAISS index position
        self.dimension = 1536  # OpenAI ada-002 embedding dimension
        self.storage_path = Path("./vector_store")
        self.storage_path.mkdir(exist_ok=True)
        
        if self.use_faiss:
            self._init_faiss()
        else:
            self._init_pinecone()
    
    def _init_faiss(self):
        """Initialize FAISS index."""
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is not available. Install with: pip install faiss-cpu")
        
        index_path = self.storage_path / "faiss_index.index"
        metadata_path = self.storage_path / "metadata.pkl"
        
        id_mapping_path = self.storage_path / "id_mapping.pkl"
        
        if index_path.exists():
            # Load existing index
            self.index = faiss.read_index(str(index_path))
            with open(metadata_path, "rb") as f:
                self.metadata_store = pickle.load(f)
            if id_mapping_path.exists():
                with open(id_mapping_path, "rb") as f:
                    self.id_to_index = pickle.load(f)
            else:
                # Rebuild id_to_index from metadata_store
                self.id_to_index = {vid: idx for idx, vid in enumerate(self.metadata_store.keys())}
        else:
            # Create new index
            self.index = faiss.IndexFlatL2(self.dimension)
    
    def _init_pinecone(self):
        """Initialize Pinecone client."""
        if not PINECONE_AVAILABLE:
            raise ImportError("Pinecone is not available. Install with: pip install pinecone")
        
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY is required when using Pinecone")
        
        self.pc = Pinecone(api_key=api_key)
        index_name = os.getenv("PINECONE_INDEX_NAME", "document-search")
        
        # Check if index exists, create if not
        existing_indexes = self.pc.list_indexes()
        index_names = [idx.name for idx in existing_indexes] if hasattr(existing_indexes, '__iter__') else []
        
        if index_name not in index_names:
            # Try to create index with ServerlessSpec if available
            try:
                if ServerlessSpec:
                    self.pc.create_index(
                        name=index_name,
                        dimension=self.dimension,
                        metric="cosine",
                        spec=ServerlessSpec(
                            cloud="aws",
                            region=os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
                        )
                    )
                else:
                    # Fallback for newer Pinecone API
                    self.pc.create_index(
                        name=index_name,
                        dimension=self.dimension,
                        metric="cosine"
                    )
            except Exception as e:
                raise Exception(f"Error creating Pinecone index: {str(e)}")
        
        self.index = self.pc.Index(index_name)
    
    def add_vectors(
        self, 
        vectors: List[List[float]], 
        texts: List[str], 
        metadata: List[Dict] = None
    ) -> List[str]:
        """
        Add vectors to the store.
        
        Args:
            vectors: List of embedding vectors
            texts: List of text chunks
            metadata: Optional list of metadata dictionaries
            
        Returns:
            List of IDs for the added vectors
        """
        if not vectors or not texts:
            return []
        
        ids = []
        
        if self.use_faiss:
            # Convert to numpy array
            vectors_array = np.array(vectors).astype('float32')
            
            # Get starting index
            start_idx = self.index.ntotal
            
            # Generate IDs and store metadata
            for i, text in enumerate(texts):
                vector_id = str(uuid.uuid4())
                ids.append(vector_id)
                
                # Store metadata
                self.metadata_store[vector_id] = {
                    "text": text,
                    "metadata": metadata[i] if metadata and i < len(metadata) else {}
                }
                
                # Map ID to index position
                self.id_to_index[vector_id] = start_idx + i
            
            # Add to FAISS index
            self.index.add(vectors_array)
            
            # Save index and metadata
            self._save_faiss()
        else:
            # Pinecone
            vectors_to_upsert = []
            for i, (vector, text) in enumerate(zip(vectors, texts)):
                vector_id = str(uuid.uuid4())
                ids.append(vector_id)
                
                meta = {
                    "text": text,
                    **(metadata[i] if metadata and i < len(metadata) else {})
                }
                
                vectors_to_upsert.append({
                    "id": vector_id,
                    "values": vector,
                    "metadata": meta
                })
            
            # Upsert in batches
            batch_size = 100
            for i in range(0, len(vectors_to_upsert), batch_size):
                batch = vectors_to_upsert[i:i + batch_size]
                self.index.upsert(vectors=batch)
        
        return ids
    
    def search(self, query_vector: List[float], k: int = 5) -> List[Dict]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query embedding vector
            k: Number of results to return
            
        Returns:
            List of dictionaries with 'text', 'metadata', and 'score' keys
        """
        results = []
        
        if self.use_faiss:
            # Convert to numpy array
            query_array = np.array([query_vector]).astype('float32')
            
            # Search
            distances, indices = self.index.search(query_array, k)
            
            # Get results - map FAISS index back to vector_id
            index_to_id = {v: k for k, v in self.id_to_index.items()}
            
            for i, idx in enumerate(indices[0]):
                if idx in index_to_id:
                    vector_id = index_to_id[idx]
                    stored_data = self.metadata_store.get(vector_id)
                    
                    if stored_data:
                        results.append({
                            "text": stored_data["text"],
                            "metadata": stored_data["metadata"],
                            "score": float(distances[0][i])
                        })
        else:
            # Pinecone
            query_results = self.index.query(
                vector=query_vector,
                top_k=k,
                include_metadata=True
            )
            
            for match in query_results.matches:
                results.append({
                    "text": match.metadata.get("text", ""),
                    "metadata": {k: v for k, v in match.metadata.items() if k != "text"},
                    "score": float(match.score)
                })
        
        return results
    
    def _save_faiss(self):
        """Save FAISS index and metadata to disk."""
        if self.use_faiss and self.index:
            index_path = self.storage_path / "faiss_index.index"
            metadata_path = self.storage_path / "metadata.pkl"
            id_mapping_path = self.storage_path / "id_mapping.pkl"
            
            faiss.write_index(self.index, str(index_path))
            with open(metadata_path, "wb") as f:
                pickle.dump(self.metadata_store, f)
            with open(id_mapping_path, "wb") as f:
                pickle.dump(self.id_to_index, f)
    
    def clear_all(self):
        """Clear all vectors from the store."""
        if self.use_faiss:
            self.index = faiss.IndexFlatL2(self.dimension)
            self.metadata_store = {}
            self.id_to_index = {}
            self._save_faiss()
        else:
            # Pinecone - delete and recreate index
            index_name = os.getenv("PINECONE_INDEX_NAME", "document-search")
            self.pc.delete_index(index_name)
            self._init_pinecone()

