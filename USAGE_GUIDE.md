# RAG Console Application - Usage Guide

This guide provides detailed instructions for using the RAG (Retrieval-Augmented Generation) Console Application.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Installation](#installation)
3. [Basic Usage](#basic-usage)
4. [Advanced Features](#advanced-features)
5. [Configuration](#configuration)
6. [Troubleshooting](#troubleshooting)
7. [Performance Optimization](#performance-optimization)

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd rag

# Run setup script
python setup.py

# Test installation
python test_installation.py

# Start the application
python rag_console.py
```

### 2. First Steps

```bash
# Start the application
python rag_console.py

# Load the sample document
RAG> load documents/sample.md

# Ask your first question
RAG> What is RAG?

# Get help
RAG> help

# Exit
RAG> exit
```

## Installation

### System Requirements

- **Python**: 3.8 or higher
- **RAM**: 4GB minimum, 16GB recommended
- **Storage**: 20GB for models and data
- **GPU**: Optional but recommended for better performance

### Step-by-Step Installation

1. **Prepare Environment**

   ```bash
   # Create virtual environment (recommended)
   python -m venv venv

   # Activate virtual environment
   # Windows:
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

2. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Create Directories**

   ```bash
   # Create required directories
   mkdir data documents logs evaluation/results
   ```

4. **Verify Installation**
   ```bash
   python test_installation.py
   ```

## Basic Usage

### Starting the Application

```bash
python rag_console.py
```

You'll see the welcome banner and initialization process.

### Core Commands

#### Loading Documents

```bash
# Load a specific file
RAG> load documents/sample.md

# Load with relative path
RAG> load ../my-docs/document.md

# Load with absolute path
RAG> load /full/path/to/document.md
```

**Supported formats**: Markdown (.md) files only

#### Querying Documents

```bash
# Simple question
RAG> What is machine learning?

# Complex question
RAG> How does the embedding model work in this RAG system?

# Using query command explicitly
RAG> query Explain the benefits of using ChromaDB
```

#### Managing Documents

```bash
# List all indexed documents
RAG> list

# Remove a specific document
RAG> remove documents/sample.md

# Clear all documents (with confirmation)
RAG> clear
```

#### System Information

```bash
# Show system information
RAG> info

# Show current configuration
RAG> config

# Show available commands
RAG> help
```

### Understanding Responses

Each response includes:

1. **Answer**: Generated response based on retrieved context
2. **Confidence Score**: Similarity-based confidence (0-100%)
3. **Sources**: Documents and sections used
4. **Metadata**: Number of chunks retrieved

Example response format:

```
Question: What is RAG?

Answer: [Generated response about RAG]

Confidence: 85%
Chunks used: 3

Sources:
1. sample.md (similarity: 92%) - Introduction
2. sample.md (similarity: 78%) - How RAG Works
```

## Advanced Features

### Document Processing

The system intelligently processes Markdown documents:

- **Semantic Chunking**: Splits by headers and sections
- **Metadata Extraction**: Preserves document structure
- **Overlap Management**: Ensures context continuity
- **Content Cleaning**: Handles code blocks and special formatting

### Retrieval Strategy

- **Vector Similarity**: Uses cosine similarity for retrieval
- **Metadata Filtering**: Can filter by document source
- **Relevance Scoring**: Ranks retrieved chunks by relevance
- **Context Window**: Manages information for model input

### Response Generation

- **Context Integration**: Combines multiple retrieved chunks
- **Source Attribution**: References original documents
- **Response Filtering**: Removes incomplete sentences
- **Template-based**: Uses configurable prompt templates

### Evaluation with RAGAS

```python
# Run programmatic evaluation
from evaluation.evaluator import RAGEvaluator

evaluator = RAGEvaluator(rag_system)
results = evaluator.run_full_evaluation()
```

Metrics evaluated:

- **Faithfulness**: Response accuracy to context
- **Answer Relevancy**: Response relevance to question
- **Context Precision**: Quality of retrieved chunks
- **Context Recall**: Coverage of relevant information

## Configuration

### Configuration File Location

Main configuration: `config/config.yaml`

### Key Configuration Sections

#### Model Configuration

```yaml
models:
  language_model:
    name: 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'
    device: 'auto' # auto, cpu, cuda
    temperature: 0.7

  embedding_model:
    name: 'all-MiniLM-L6-v2'
    device: 'auto'
```

#### Document Processing

```yaml
document_processing:
  chunk_size: 500 # Characters per chunk
  chunk_overlap: 50 # Overlap between chunks
  min_chunk_size: 100 # Minimum chunk size
```

#### Retrieval Settings

```yaml
retrieval:
  top_k: 3 # Number of chunks to retrieve
  similarity_threshold: 0.3 # Minimum similarity score
  max_context_length: 1500 # Maximum context characters
```

#### Generation Settings

```yaml
generation:
  max_new_tokens: 512
  context_template: |
    Context information is below.
    ---------------------
    {context}
    ---------------------
    Given the context information, answer the query.
    Query: {query}
    Answer:
```

### Environment Variables

Override configuration with environment variables:

```bash
export RAG_MODELS_LANGUAGE_MODEL_DEVICE=cpu
export RAG_RETRIEVAL_TOP_K=5
export RAG_APP_LOG_LEVEL=DEBUG
```

## Troubleshooting

### Common Issues

#### 1. Import Errors

**Problem**: `ModuleNotFoundError` when starting

**Solutions**:

```bash
# Reinstall dependencies
pip install -r requirements.txt

# Check Python version
python --version  # Should be 3.8+

# Activate virtual environment
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
```

#### 2. Memory Issues

**Problem**: Out of memory errors during model loading

**Solutions**:

- Use CPU instead of GPU: Set `device: "cpu"` in config
- Reduce batch size in configuration
- Close other applications
- Increase virtual memory/swap

#### 3. Model Download Failures

**Problem**: Models fail to download on first run

**Solutions**:

- Check internet connection
- Ensure sufficient disk space (20GB+)
- Try running again (downloads are cached)
- Use VPN if behind corporate firewall

#### 4. Slow Performance

**Problem**: Long response times

**Solutions**:

- Enable GPU: Set `device: "auto"` or `"cuda"`
- Reduce chunk size: Lower `chunk_size` in config
- Limit retrieval: Reduce `top_k` value
- Use faster embedding model: Switch to `all-MiniLM-L6-v2`

#### 5. Poor Response Quality

**Problem**: Irrelevant or low-quality responses

**Solutions**:

- Lower similarity threshold: Reduce `similarity_threshold`
- Increase context: Raise `max_context_length`
- Adjust chunk size: Try different `chunk_size` values
- Check document quality: Ensure well-formatted Markdown

### Debugging Steps

1. **Check Logs**

   ```bash
   # View application logs
   cat logs/application.log

   # Enable debug logging
   export RAG_APP_LOG_LEVEL=DEBUG
   ```

2. **Test Installation**

   ```bash
   python test_installation.py
   ```

3. **Verify Configuration**

   ```bash
   # Start application and check config
   RAG> config
   ```

4. **Test Basic Functionality**

   ```bash
   # Load sample document
   RAG> load documents/sample.md

   # Test simple query
   RAG> What is this document about?
   ```

## Performance Optimization

### Hardware Optimization

#### GPU Usage

```yaml
# Enable GPU acceleration
models:
  language_model:
    device: 'cuda'
  embedding_model:
    device: 'cuda'
```

#### Memory Management

```yaml
# Optimize for limited memory
document_processing:
  chunk_size: 300 # Smaller chunks

retrieval:
  top_k: 2 # Fewer chunks

generation:
  max_new_tokens: 256 # Shorter responses
```

### Configuration Tuning

#### For Speed

```yaml
models:
  embedding_model:
    name: 'all-MiniLM-L6-v2' # Fastest model

document_processing:
  chunk_size: 300 # Smaller chunks

retrieval:
  top_k: 2 # Fewer retrievals
```

#### For Quality

```yaml
models:
  embedding_model:
    name: 'all-mpnet-base-v2' # Higher quality

document_processing:
  chunk_size: 800 # Larger chunks
  chunk_overlap: 100 # More overlap

retrieval:
  top_k: 5 # More context
  similarity_threshold: 0.2 # More lenient
```

#### For Memory Efficiency

```yaml
models:
  language_model:
    device: 'cpu' # Use CPU

performance:
  batch_size: 16 # Smaller batches
  memory_efficient: true # Enable optimizations
```

### Document Optimization

#### Best Practices for Markdown Documents

1. **Clear Structure**

   - Use headers (# ## ###) for sections
   - Keep paragraphs focused
   - Use consistent formatting

2. **Content Organization**

   - Start with overview/summary
   - Use bullet points for lists
   - Include relevant examples

3. **Size Considerations**
   - Aim for 1000-10000 words per document
   - Split very large documents
   - Remove unnecessary formatting

#### Example Well-Structured Document

```markdown
# Document Title

## Overview

Brief summary of the document content.

## Main Content

### Section 1

Detailed explanation with examples.

### Section 2

Additional information with:

- Clear bullet points
- Specific details
- Actionable information

## Conclusion

Summary and key takeaways.
```

### Monitoring Performance

#### Built-in Metrics

```bash
# View system information
RAG> info

# Check response times in logs
grep "Query processed" logs/application.log
```

#### Custom Evaluation

```python
from evaluation.evaluator import RAGEvaluator

evaluator = RAGEvaluator(rag_system)
results = evaluator.run_full_evaluation()
evaluator.print_evaluation_summary(results)
```

This comprehensive guide should help you get the most out of your RAG Console Application. For additional support, check the logs directory and the troubleshooting section.
