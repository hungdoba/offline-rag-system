"""Document processing for Markdown files."""

import os
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
import markdown
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class DocumentChunk:
    """Represents a chunk of document text with metadata."""

    def __init__(
        self,
        text: str,
        metadata: Dict[str, Any],
        chunk_id: Optional[str] = None
    ):
        self.text = text
        self.metadata = metadata
        self.chunk_id = chunk_id or self._generate_id()

    def _generate_id(self) -> str:
        """Generate a unique ID for the chunk."""
        content = f"{self.text}_{self.metadata.get('source', '')}"
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary representation."""
        return {
            'id': self.chunk_id,
            'text': self.text,
            'metadata': self.metadata
        }


class MarkdownProcessor:
    """Processes Markdown documents for RAG system."""

    def __init__(self, config: Dict[str, Any]):
        self.chunk_size = config.get('chunk_size', 500)
        self.chunk_overlap = config.get('chunk_overlap', 50)
        self.min_chunk_size = config.get('min_chunk_size', 100)
        self.preserve_metadata = config.get('preserve_metadata', True)

        # Initialize markdown processor with extensions
        self.md_processor = markdown.Markdown(
            extensions=['meta', 'toc', 'tables', 'fenced_code']
        )

    def load_document(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Load and parse a Markdown document."""
        try:
            path = Path(file_path)
            if not path.exists():
                logger.error(f"File not found: {file_path}")
                return None

            if path.suffix.lower() != '.md':
                logger.error(f"File is not a Markdown file: {file_path}")
                return None

            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Parse markdown
            html_content = self.md_processor.convert(content)

            # Extract metadata (ChromaDB compatible - only simple types)
            metadata = {
                'source': str(path),
                'filename': path.name,
                'file_size': path.stat().st_size,
                'modified_time': path.stat().st_mtime,
            }

            # Add markdown metadata as strings
            md_meta = getattr(self.md_processor, 'Meta', {})
            if md_meta:
                for key, value in md_meta.items():
                    if isinstance(value, (str, int, float, bool)):
                        metadata[f'md_{key}'] = value
                    elif isinstance(value, list):
                        metadata[f'md_{key}'] = ', '.join(
                            str(v) for v in value)
                    else:
                        metadata[f'md_{key}'] = str(value)

            # Extract plain text
            soup = BeautifulSoup(html_content, 'html.parser')
            plain_text = soup.get_text()

            # Extract structure information and flatten it
            structure = self._extract_structure(content)

            # Add structure info as simple metadata
            metadata['header_count'] = len(structure.get('headers', []))
            metadata['code_block_count'] = len(
                structure.get('code_blocks', []))
            metadata['link_count'] = len(structure.get('links', []))
            metadata['image_count'] = len(structure.get('images', []))

            # Store first few headers as text
            headers = structure.get('headers', [])
            if headers:
                metadata['first_header'] = headers[0].get('text', '')
                if len(headers) > 1:
                    metadata['second_header'] = headers[1].get('text', '')

            logger.info(
                f"Loaded document: {path.name} ({len(plain_text)} characters)")

            return {
                'content': plain_text,
                'raw_content': content,
                'html_content': html_content,
                'metadata': metadata,
                'structure': structure  # Keep structure separate for internal use
            }

        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            return None

    def chunk_document(self, document: Dict[str, Any]) -> List[DocumentChunk]:
        """Split document into chunks with overlap."""
        content = document['content']
        metadata = document['metadata']

        chunks = []

        # Try semantic chunking first (by sections)
        semantic_chunks = self._semantic_chunk(
            document['raw_content'], metadata)

        if semantic_chunks:
            # Further split large semantic chunks
            for chunk_text, chunk_meta in semantic_chunks:
                if len(chunk_text) <= self.chunk_size:
                    chunks.append(DocumentChunk(chunk_text, chunk_meta))
                else:
                    # Split large semantic chunks
                    sub_chunks = self._split_text(chunk_text, chunk_meta)
                    chunks.extend(sub_chunks)
        else:
            # Fallback to simple text splitting
            chunks = self._split_text(content, metadata)

        # Filter out chunks that are too small
        chunks = [chunk for chunk in chunks if len(
            chunk.text.strip()) >= self.min_chunk_size]

        logger.info(
            f"Created {len(chunks)} chunks from document {metadata['filename']}")
        return chunks

    def _semantic_chunk(self, content: str, base_metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """Split content by semantic sections (headers)."""
        chunks = []

        # Split by headers
        lines = content.split('\n')
        current_section = []
        current_header = ""
        section_level = 0

        for line in lines:
            header_match = re.match(r'^(#{1,6})\s+(.+)', line)

            if header_match:
                # Save previous section
                if current_section:
                    section_text = '\n'.join(current_section).strip()
                    if section_text:
                        metadata = base_metadata.copy()
                        # Ensure ChromaDB compatible metadata
                        metadata.update({
                            'section_header': current_header,
                            'section_level': int(section_level),
                            'chunk_type': 'section'
                        })
                        chunks.append((section_text, metadata))

                # Start new section
                current_header = header_match.group(2)
                section_level = len(header_match.group(1))
                current_section = [line]
            else:
                current_section.append(line)

        # Add final section
        if current_section:
            section_text = '\n'.join(current_section).strip()
            if section_text:
                metadata = base_metadata.copy()
                # Ensure ChromaDB compatible metadata
                metadata.update({
                    'section_header': current_header,
                    'section_level': int(section_level),
                    'chunk_type': 'section'
                })
                chunks.append((section_text, metadata))

        return chunks

    def _split_text(self, text: str, base_metadata: Dict[str, Any]) -> List[DocumentChunk]:
        """Split text into fixed-size chunks with overlap."""
        chunks = []
        words = text.split()

        if not words:
            return chunks

        # Estimate words per chunk
        avg_word_length = sum(len(word) for word in words) / len(words)
        words_per_chunk = int(self.chunk_size / avg_word_length)
        overlap_words = int(self.chunk_overlap / avg_word_length)

        start_idx = 0
        chunk_num = 0

        while start_idx < len(words):
            end_idx = min(start_idx + words_per_chunk, len(words))
            chunk_words = words[start_idx:end_idx]
            chunk_text = ' '.join(chunk_words)

            # Create metadata for this chunk (ChromaDB compatible)
            metadata = base_metadata.copy()
            metadata.update({
                'chunk_index': int(chunk_num),
                'chunk_type': 'fixed_size',
                'start_word': int(start_idx),
                'end_word': int(end_idx)
            })

            chunks.append(DocumentChunk(chunk_text, metadata))

            chunk_num += 1
            start_idx = end_idx - overlap_words

            # Avoid infinite loop
            if start_idx <= 0:
                start_idx = end_idx

        return chunks

    def _extract_structure(self, content: str) -> Dict[str, Any]:
        """Extract document structure information."""
        structure = {
            'headers': [],
            'code_blocks': [],
            'links': [],
            'images': []
        }

        lines = content.split('\n')

        for i, line in enumerate(lines):
            # Extract headers
            header_match = re.match(r'^(#{1,6})\s+(.+)', line)
            if header_match:
                structure['headers'].append({
                    'level': len(header_match.group(1)),
                    'text': header_match.group(2),
                    'line': i + 1
                })

            # Extract code blocks
            if line.strip().startswith('```'):
                language = line.strip()[3:].strip()
                structure['code_blocks'].append({
                    'language': language,
                    'line': i + 1
                })

            # Extract links
            link_matches = re.findall(r'\[([^\]]+)\]\(([^\)]+)\)', line)
            for text, url in link_matches:
                structure['links'].append({
                    'text': text,
                    'url': url,
                    'line': i + 1
                })

            # Extract images
            img_matches = re.findall(r'!\[([^\]]*)\]\(([^\)]+)\)', line)
            for alt_text, url in img_matches:
                structure['images'].append({
                    'alt_text': alt_text,
                    'url': url,
                    'line': i + 1
                })

        return structure
