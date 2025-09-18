# RAG Console Application

A Python-based Retrieval-Augmented Generation (RAG) console application that operates entirely offline using TinyLlama 1.1B model and processes Markdown documents.

## Features

- Offline RAG system with TinyLlama 1.1B
- Markdown document processing
- ChromaDB vector storage
- Console-based interface
- RAGAS evaluation framework

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python rag_console.py
   ```

## Project Structure

```
rag/
├── src/
│   ├── core/                 # Core RAG components
│   ├── services/            # Model and database services
│   ├── utils/               # Utility functions
├── config/                  # Configuration files
├── data/                    # Vector database storage
├── documents/              # Input markdown documents
├── evaluation/             # RAGAS evaluation results
├── rag_console.py          # Main application entry point
└── requirements.txt        # Dependencies
```

## Usage

1. Place your Markdown documents in the `documents/` folder
2. Run the application: `python rag_console.py`
3. Use commands like:
   - `load <file>` - Load a document
   - `query <question>` - Ask a question
   - `exit` - Quit the application

## Configuration

Edit `config/config.yaml` to customize:

- Model parameters
- Chunk sizes
- Retrieval settings
- Performance options
