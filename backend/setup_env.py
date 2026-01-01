"""
Helper script to set up environment variables
"""
import os
from pathlib import Path

def create_env_file():
    """Create .env file from example if it doesn't exist."""
    env_path = Path(".env")
    env_example_path = Path("env.example")
    
    if env_path.exists():
        print(".env file already exists. Skipping creation.")
        return
    
    if not env_example_path.exists():
        print("env.example file not found. Creating default .env file...")
        default_content = """# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Vector Database Configuration
# For Pinecone
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=your_pinecone_environment_here
PINECONE_INDEX_NAME=document-search

# For FAISS (local, no API key needed)
USE_FAISS=true

# Application Configuration
UPLOAD_DIR=./uploads
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
"""
        with open(env_path, "w") as f:
            f.write(default_content)
    else:
        import shutil
        shutil.copy(env_example_path, env_path)
        print(".env file created from env.example")
    
    print("\n⚠️  IMPORTANT: Please edit .env file and add your API keys:")
    print("   - OPENAI_API_KEY (required)")
    print("   - PINECONE_API_KEY (optional, if using Pinecone)")

if __name__ == "__main__":
    create_env_file()

