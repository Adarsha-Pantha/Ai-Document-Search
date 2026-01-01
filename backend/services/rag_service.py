"""
RAG Service
Handles Retrieval Augmented Generation pipeline
"""
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from typing import List, Dict
import os


class RAGService:
    """Service for RAG (Retrieval Augmented Generation) operations."""
    
    def __init__(self, embedding_service, vector_store):
        """
        Initialize the RAG service.
        
        Args:
            embedding_service: Instance of EmbeddingService
            vector_store: Instance of VectorStore
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        
        self.llm = ChatOpenAI(
            openai_api_key=api_key,
            model_name="gpt-3.5-turbo",
            temperature=0.7
        )
        
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant that answers questions based on the provided context from documents.
            
Use only the information from the context to answer the question. If the context doesn't contain enough information to answer the question, say so.

Be concise, accurate, and helpful. If you're not sure about something based on the context, mention that."""),
            ("human", """Context from documents:
{context}

Question: {question}

Answer based on the context above:""")
        ])
    
    def get_context(self, query: str, k: int = 5) -> str:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: User query
            k: Number of chunks to retrieve
            
        Returns:
            Formatted context string
        """
        # Generate query embedding
        query_embedding = self.embedding_service.generate_query_embedding(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, k=k)
        
        # Format context
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[Document {i}]\n{result['text']}\n")
        
        return "\n".join(context_parts)
    
    def generate_response(self, query: str, k: int = 5) -> str:
        """
        Generate a response using RAG.
        
        Args:
            query: User query
            k: Number of context chunks to retrieve
            
        Returns:
            Generated response
        """
        try:
            # Retrieve context
            context = self.get_context(query, k)
            
            # If no context found
            if not context or not context.strip():
                return "I couldn't find any relevant information in the uploaded documents to answer your question. Please make sure documents are uploaded and processed."
            
            # Format prompt
            messages = self.prompt_template.format_messages(
                context=context,
                question=query
            )
            
            # Generate response
            response = self.llm.invoke(messages)
            
            return response.content
        except Exception as e:
            raise Exception(f"Error generating RAG response: {str(e)}")

