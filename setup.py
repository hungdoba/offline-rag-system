"""Setup script for the RAG Console Application."""

import os
import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required.")
        print(f"Current version: {sys.version}")
        return False
    print(f"✓ Python version: {sys.version}")
    return True


def install_dependencies():
    """Install required dependencies."""
    print("Installing dependencies...")

    try:
        # Install requirements
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        return False


def create_directories():
    """Create necessary directories."""
    directories = [
        "data",
        "documents",
        "logs",
        "evaluation/results"
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")


def create_sample_document():
    """Create a sample Markdown document for testing."""
    sample_content = """# Sample Document

This is a sample Markdown document for testing the RAG system.

## Introduction

Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation. It allows language models to access and use external knowledge sources to provide more accurate and informative responses.

## How RAG Works

1. **Document Indexing**: Documents are processed and stored in a vector database
2. **Query Processing**: User queries are converted to vector representations
3. **Retrieval**: Relevant document chunks are retrieved based on similarity
4. **Generation**: A language model generates responses using the retrieved context

## Benefits

- **Improved Accuracy**: Access to external knowledge reduces hallucinations
- **Up-to-date Information**: Can incorporate recent documents without retraining
- **Transparency**: Sources can be cited and verified
- **Efficiency**: Smaller models can perform better with relevant context

## Technical Components

### Vector Database
ChromaDB is used for storing and retrieving document embeddings efficiently.

### Embedding Model
Sentence transformers convert text into high-dimensional vectors for semantic search.

### Language Model
TinyLlama 1.1B provides text generation capabilities in a compact model.

## Getting Started

To use this RAG system:

1. Place your Markdown documents in the `documents/` folder
2. Run `python rag_console.py` to start the application
3. Use the `load` command to index your documents
4. Ask questions using natural language

Enjoy exploring the RAG system!
"""

    sample_file = Path("documents/sample.md")
    with open(sample_file, 'w', encoding='utf-8') as f:
        f.write(sample_content)

    print(f"✓ Created sample document: {sample_file}")


def main():
    """Main setup function."""
    print("RAG Console Application Setup")
    print("=" * 40)

    # Check Python version
    if not check_python_version():
        sys.exit(1)

    # Create directories
    create_directories()

    # Install dependencies
    if not install_dependencies():
        print("Setup failed. Please install dependencies manually:")
        print("pip install -r requirements.txt")
        sys.exit(1)

    # Create sample document
    create_sample_document()

    print("\n" + "=" * 40)
    print("✓ Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run: python rag_console.py")
    print("2. Try: load documents/sample.md")
    print("3. Ask: What is RAG?")
    print("\nHappy querying! 🚀")


if __name__ == "__main__":
    main()
