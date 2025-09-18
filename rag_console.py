"""
RAG Console Application
A Python-based Retrieval-Augmented Generation system with TinyLlama 1.1B.

Usage:
    python rag_console.py
"""

import sys
import os
from pathlib import Path

# Add src directory to Python path
current_dir = Path(__file__).parent
src_dir = current_dir / "src"
sys.path.insert(0, str(src_dir))


def main():
    """Main entry point for the RAG console application."""
    try:
        from src.console import main as console_main
        console_main()
    except ImportError as e:
        print(f"Error importing modules: {e}")
        print("Please ensure all dependencies are installed:")
        print("pip install -r requirements.txt")
        sys.exit(1)
    except Exception as e:
        print(f"Error starting application: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
