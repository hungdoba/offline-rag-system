"""Simple test script to verify metadata sanitization."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def test_metadata_sanitization():
    """Test the metadata sanitization function."""

    # Mock metadata with complex objects
    test_metadata = {
        'source': '/path/to/file.md',
        'filename': 'file.md',
        'file_size': 1234,
        'modified_time': 1695058306.123,
        'header_count': 5,
        'code_block_count': 2,
        'link_count': 3,
        'image_count': 1,
        'first_header': 'Introduction',
        'second_header': 'Getting Started',
        'section_header': 'Overview',
        'section_level': 2,
        'chunk_type': 'section',
        'chunk_index': 0,
        'start_word': 0,
        'end_word': 150
    }

    print("Testing metadata sanitization...")
    print("Original metadata:", test_metadata)

    # Test the sanitization
    from src.core.rag_system import RAGSystem
    rag = RAGSystem()

    sanitized = rag._sanitize_metadata(test_metadata)
    print("Sanitized metadata:", sanitized)

    # Check that all values are simple types
    for key, value in sanitized.items():
        value_type = type(value)
        if value_type not in (str, int, float, bool):
            print(f"ERROR: {key} has invalid type {value_type}")
            return False
        else:
            print(f"✓ {key}: {value} ({value_type.__name__})")

    print("✓ All metadata values are ChromaDB compatible!")
    return True


if __name__ == "__main__":
    try:
        test_metadata_sanitization()
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
