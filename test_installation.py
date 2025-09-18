"""Test script to verify RAG system installation and functionality."""

import sys
import os
import logging
from pathlib import Path

# Add src to path
current_dir = Path(__file__).parent
src_dir = current_dir / "src"
sys.path.insert(0, str(src_dir))


def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")

    try:
        # Test basic imports
        import torch
        print("✓ PyTorch available")
    except ImportError:
        print("❌ PyTorch not available")
        return False

    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        print("✓ Transformers available")
    except ImportError:
        print("❌ Transformers not available")
        return False

    try:
        from sentence_transformers import SentenceTransformer
        print("✓ Sentence Transformers available")
    except ImportError:
        print("❌ Sentence Transformers not available")
        return False

    try:
        import chromadb
        print("✓ ChromaDB available")
    except ImportError:
        print("❌ ChromaDB not available")
        return False

    try:
        import markdown
        print("✓ Markdown parser available")
    except ImportError:
        print("❌ Markdown parser not available")
        return False

    try:
        from rich.console import Console
        print("✓ Rich UI library available")
    except ImportError:
        print("❌ Rich UI library not available")
        return False

    try:
        import yaml
        print("✓ YAML parser available")
    except ImportError:
        print("❌ YAML parser not available")
        return False

    print("✓ All core imports successful")
    return True


def test_configuration():
    """Test configuration loading."""
    print("\nTesting configuration...")

    try:
        from src.utils.config import config

        # Test basic config access
        model_config = config.get_model_config()
        processing_config = config.get_processing_config()

        print("✓ Configuration loaded successfully")
        print(
            f"  - Language Model: {model_config.get('language_model', {}).get('name', 'Unknown')}")
        print(
            f"  - Embedding Model: {model_config.get('embedding_model', {}).get('name', 'Unknown')}")
        print(
            f"  - Chunk Size: {processing_config.get('chunk_size', 'Unknown')}")

        return True

    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False


def test_document_processor():
    """Test document processing functionality."""
    print("\nTesting document processor...")

    try:
        from src.core.document_processor import MarkdownProcessor

        # Create test processor
        config = {'chunk_size': 200, 'chunk_overlap': 20, 'min_chunk_size': 50}
        processor = MarkdownProcessor(config)

        # Create test document
        test_content = """# Test Document

This is a test document for the RAG system.

## Section 1

This section contains some information about the test.

## Section 2

This section contains more information for testing the chunking functionality.
It has multiple sentences to ensure proper processing.
"""

        # Test markdown processing
        test_file = Path("test_document.md")
        with open(test_file, 'w', encoding='utf-8') as f:
            f.write(test_content)

        # Load and process document
        document = processor.load_document(str(test_file))
        if not document:
            print("❌ Failed to load test document")
            return False

        chunks = processor.chunk_document(document)

        # Clean up
        test_file.unlink()

        print(f"✓ Document processor working")
        print(f"  - Created {len(chunks)} chunks")
        print(
            f"  - Document structure extracted: {len(document['metadata']['structure']['headers'])} headers")

        return True

    except Exception as e:
        print(f"❌ Document processor test failed: {e}")
        return False


def test_basic_functionality():
    """Test basic RAG system functionality without heavy models."""
    print("\nTesting basic functionality...")

    try:
        from src.utils.config import config

        # Test config access
        retrieval_config = config.get_retrieval_config()
        generation_config = config.get_generation_config()

        print("✓ Basic functionality test passed")
        print(
            f"  - Retrieval top-k: {retrieval_config.get('top_k', 'Unknown')}")
        print(
            f"  - Max new tokens: {generation_config.get('max_new_tokens', 'Unknown')}")

        return True

    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False


def test_directory_structure():
    """Test if required directories exist."""
    print("\nTesting directory structure...")

    required_dirs = [
        "src/core",
        "src/services",
        "src/utils",
        "config",
        "data",
        "documents",
        "evaluation"
    ]

    all_exist = True
    for directory in required_dirs:
        path = Path(directory)
        if path.exists():
            print(f"✓ {directory}")
        else:
            print(f"❌ {directory} (missing)")
            all_exist = False

    return all_exist


def main():
    """Run all tests."""
    print("RAG System Installation Test")
    print("=" * 40)

    tests = [
        ("Directory Structure", test_directory_structure),
        ("Imports", test_imports),
        ("Configuration", test_configuration),
        ("Document Processor", test_document_processor),
        ("Basic Functionality", test_basic_functionality)
    ]

    results = {}

    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results[test_name] = False

    # Summary
    print("\n" + "=" * 40)
    print("TEST SUMMARY")
    print("=" * 40)

    passed = 0
    total = len(tests)

    for test_name, passed_test in results.items():
        status = "PASS" if passed_test else "FAIL"
        icon = "✓" if passed_test else "❌"
        print(f"{icon} {test_name}: {status}")
        if passed_test:
            passed += 1

    print(f"\nResult: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! The RAG system is ready to use.")
        print("\nNext steps:")
        print("1. Run: python rag_console.py")
        print("2. Try: load documents/sample.md")
        print("3. Ask: What is RAG?")
    else:
        print(
            f"\n⚠️  {total - passed} test(s) failed. Please check the installation.")
        print("Try running: python setup.py")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
