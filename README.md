# AI Document Search - RAG Chatbot

A powerful AI-powered document search and chat application using RAG (Retrieval Augmented Generation) technology. Upload PDF documents and interact with them using natural language queries.

## Features

- 📄 PDF document upload and processing
- 🔍 Semantic search using vector embeddings
- 💬 Natural language chat interface
- 🤖 Powered by OpenAI and LangChain
- 🗄️ Vector database support (Pinecone or FAISS)
- 🎨 Modern UI with React and Tailwind CSS
- 🐳 Docker deployment ready
- ☁️ Vercel deployment ready

## Tech Stack

### Frontend
- **React** - UI framework
- **Tailwind CSS** - Styling
- **Vite** - Build tool
- **Axios** - HTTP client

### Backend
- **FastAPI** - Python web framework
- **OpenAI** - LLM provider
- **LangChain** - LLM orchestration
- **Pinecone/FAISS** - Vector database

## Project Structure

```
.
├── frontend/          # React frontend application
│   ├── src/
│   │   ├── components/
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── backend/           # FastAPI backend application
│   ├── main.py
│   ├── requirements.txt
│   └── .env.example
├── docker-compose.yml
└── README.md
```

## Setup Instructions

### Prerequisites

- **Node.js** (v18 or higher)
- **Python** (v3.11 or higher)
- **Docker** (optional, for containerized deployment)
- **OpenAI API Key**
- **Pinecone API Key** (optional, if using Pinecone instead of FAISS)

### Backend Setup

1. Navigate to the backend directory:
```bash
cd backend
```

2. Create a virtual environment:
```bash
python -m venv venv
```

3. Activate the virtual environment:
```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

5. Create a `.env` file:
```bash
# Option 1: Use the helper script
python setup_env.py

# Option 2: Manual creation
copy env.example .env  # Windows
cp env.example .env    # macOS/Linux
```

6. Update the `.env` file with your API keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here  # Optional
USE_FAISS=true  # Set to false if using Pinecone
```

**Important:** You must add your OpenAI API key for the application to work.

7. Run the backend server:
```bash
python main.py
# Or
uvicorn main:app --reload
```

The backend will be available at `http://localhost:8000`

### Frontend Setup

1. Navigate to the frontend directory:
```bash
cd frontend
```

2. Install dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm run dev
```

The frontend will be available at `http://localhost:3000`

### Docker Setup

1. Create a `.env` file in the backend directory with your API keys.

2. Run with Docker Compose:
```bash
docker-compose up --build
```

This will start both frontend and backend services.

## API Endpoints

### Upload Document
```
POST /api/upload
Content-Type: multipart/form-data

Body: file (PDF file)
Response: { 
    "success": true, 
    "message": "Document processed successfully...", 
    "document_id": "uuid-here" 
}
```

### Chat
```
POST /api/chat
Content-Type: application/json

Body: { "message": "Your question here" }
Response: { "response": "AI response based on document context" }
```

### List Documents
```
GET /api/documents

Response: { "documents": [...] }
```

## How It Works

1. **Document Upload**: PDF is uploaded and saved temporarily
2. **Text Extraction**: Text is extracted from all PDF pages
3. **Chunking**: Text is split into smaller chunks using LangChain's RecursiveCharacterTextSplitter
4. **Embedding**: Each chunk is converted to a vector embedding using OpenAI's text-embedding-ada-002
5. **Storage**: Embeddings are stored in the vector database (FAISS or Pinecone)
6. **Query Processing**: When you ask a question:
   - Query is converted to an embedding
   - Similar chunks are retrieved from the vector database
   - Context is built from retrieved chunks
   - LLM (GPT-3.5-turbo) generates a response based on the context

## Implementation Status

✅ **Completed:**
- PDF text extraction
- Text chunking with LangChain
- Embedding generation with OpenAI
- Vector database integration (FAISS/Pinecone)
- RAG pipeline implementation
- Document upload and processing
- Chat interface with RAG responses

🚧 **Future Enhancements:**
- Document management (list, delete)
- Conversation history
- Streaming responses
- Authentication
- Multiple document support
- Enhanced error handling

## Environment Variables

### Backend (.env)
- `OPENAI_API_KEY` - Your OpenAI API key (required)
- `PINECONE_API_KEY` - Pinecone API key (optional)
- `PINECONE_ENVIRONMENT` - Pinecone environment (optional)
- `PINECONE_INDEX_NAME` - Pinecone index name (default: document-search)
- `USE_FAISS` - Use FAISS instead of Pinecone (default: true)
- `CHUNK_SIZE` - Text chunk size for processing (default: 1000)
- `CHUNK_OVERLAP` - Overlap between chunks (default: 200)

## Deployment

### Vercel (Frontend)

1. Install Vercel CLI:
```bash
npm i -g vercel
```

2. Deploy:
```bash
cd frontend
vercel
```

### Docker

Build and run with Docker Compose:
```bash
docker-compose up --build
```

## License

MIT

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

