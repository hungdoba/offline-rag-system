# Sample Document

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
