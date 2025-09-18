"""Main RAG system integrating all components."""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from ..utils.config import config
from ..core.document_processor import MarkdownProcessor, DocumentChunk
from ..services.embedding_service import EmbeddingService
from ..services.vector_store import VectorStore
from ..services.language_model import LanguageModelService

logger = logging.getLogger(__name__)


class RAGSystem:
    """Main RAG system orchestrating all components."""

    def __init__(self, config_manager=None):
        self.config = config_manager or config

        # Initialize components
        self.document_processor = None
        self.embedding_service = None
        self.vector_store = None
        self.language_model = None

        self._initialize_components()

    def _initialize_components(self):
        """Initialize all RAG components."""
        try:
            logger.info("Initializing RAG system components...")

            # Initialize document processor
            processing_config = self.config.get_processing_config()
            self.document_processor = MarkdownProcessor(processing_config)

            # Initialize embedding service
            embedding_config = self.config.get_model_config().get('embedding_model', {})
            self.embedding_service = EmbeddingService(embedding_config)

            # Initialize vector store
            vector_config = self.config.get('vector_database', {})
            self.vector_store = VectorStore(vector_config)

            # Initialize language model
            lm_config = self.config.get_model_config().get('language_model', {})
            self.language_model = LanguageModelService(lm_config)

            logger.info("RAG system initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing RAG system: {e}")
            raise

    def load_document(self, file_path: str, overwrite: bool = False) -> bool:
        """Load and index a document."""
        try:
            logger.info(f"Loading document: {file_path}")

            # Load document
            document = self.document_processor.load_document(file_path)
            if not document:
                logger.error(f"Failed to load document: {file_path}")
                return False

            # Check if document already exists
            source_path = str(Path(file_path).resolve())
            if not overwrite:
                existing_sources = self.vector_store.list_sources()
                if source_path in existing_sources:
                    logger.info(f"Document already indexed: {file_path}")
                    return True
            else:
                # Remove existing version
                self.vector_store.delete_by_source(source_path)

            # Chunk document
            chunks = self.document_processor.chunk_document(document)
            if not chunks:
                logger.warning(f"No chunks created for document: {file_path}")
                return False

            # Generate embeddings
            texts = [chunk.text for chunk in chunks]
            embeddings = self.embedding_service.embed_texts(texts)

            # Convert embeddings to lists for vector store
            embedding_lists = []
            for emb in embeddings:
                if hasattr(emb, 'tolist'):
                    embedding_lists.append(emb.tolist())
                else:
                    embedding_lists.append(emb)

            # Prepare data for vector store
            metadatas = []
            ids = []

            for i, chunk in enumerate(chunks):
                metadata = self._sanitize_metadata(chunk.metadata.copy())
                # Ensure consistent source path
                metadata['source'] = source_path
                metadatas.append(metadata)
                ids.append(f"{chunk.chunk_id}_{i}")

            # Store in vector database
            self.vector_store.add_documents(
                embeddings=embedding_lists,
                texts=texts,
                metadatas=metadatas,
                ids=ids
            )

            logger.info(
                f"Successfully indexed document: {file_path} ({len(chunks)} chunks)")
            return True

        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            return False

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize metadata to ensure ChromaDB compatibility."""
        sanitized = {}

        for key, value in metadata.items():
            if value is None:
                continue
            elif isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif isinstance(value, (list, tuple)):
                # Convert lists to comma-separated strings
                sanitized[key] = ', '.join(str(v) for v in value)
            elif isinstance(value, dict):
                # Skip complex dictionaries or convert to string representation
                continue
            else:
                # Convert other types to string
                sanitized[key] = str(value)

        return sanitized

    def query(self, question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        """Query the RAG system."""
        try:
            logger.info(f"Processing query: {question[:100]}...")

            # Get retrieval configuration
            retrieval_config = self.config.get_retrieval_config()
            k = top_k or retrieval_config.get('top_k', 3)
            similarity_threshold = retrieval_config.get(
                'similarity_threshold', 0.3)

            # Generate query embedding
            query_embedding = self.embedding_service.embed_query(question)

            # Convert to list if it's a numpy array
            if hasattr(query_embedding, 'tolist'):
                query_embedding_list = query_embedding.tolist()
            else:
                query_embedding_list = query_embedding

            # Retrieve relevant documents
            retrieved_docs = self.vector_store.search(
                query_embedding=query_embedding_list,
                top_k=k
            )

            # Filter by similarity threshold
            filtered_docs = [
                doc for doc in retrieved_docs
                if doc['similarity'] >= similarity_threshold
            ]

            if not filtered_docs:
                logger.warning("No relevant documents found")
                return {
                    'answer': "I couldn't find any relevant information to answer your question.",
                    'sources': [],
                    'context_used': "",
                    'confidence': 0.0
                }

            # Prepare context
            context = self._prepare_context(filtered_docs)

            # Generate response
            generation_config = self.config.get_generation_config()
            prompt_template = generation_config.get('context_template')

            formatted_prompt = self.language_model.format_prompt_with_context(
                query=question,
                context=context,
                template=prompt_template
            )

            max_tokens = generation_config.get('max_new_tokens', 512)
            answer = self.language_model.generate_response(
                prompt=formatted_prompt,
                max_new_tokens=max_tokens
            )

            # Prepare sources
            sources = self._extract_sources(filtered_docs)

            # Calculate confidence (average similarity)
            confidence = sum(doc['similarity']
                             for doc in filtered_docs) / len(filtered_docs)

            result = {
                'answer': answer,
                'sources': sources,
                'context_used': context,
                'confidence': confidence,
                'retrieved_chunks': len(filtered_docs)
            }

            logger.info(
                f"Query processed successfully (confidence: {confidence:.2f})")
            return result

        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                'answer': "I encountered an error while processing your question.",
                'sources': [],
                'context_used': "",
                'confidence': 0.0
            }

    def _prepare_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Prepare context from retrieved documents."""
        context_parts = []

        for i, doc in enumerate(retrieved_docs, 1):
            # Get source information
            metadata = doc.get('metadata', {})
            source = metadata.get('filename', 'Unknown')
            section = metadata.get('section_header', '')

            # Format context piece
            context_piece = f"[Source {i}: {source}"
            if section:
                context_piece += f" - {section}"
            context_piece += f"]\n{doc['text']}"

            context_parts.append(context_piece)

        return "\n\n".join(context_parts)

    def _extract_sources(self, retrieved_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract source information from retrieved documents."""
        sources = []
        seen_sources = set()

        for doc in retrieved_docs:
            metadata = doc.get('metadata', {})
            source_path = metadata.get('source', 'Unknown')
            filename = metadata.get('filename', Path(source_path).name)

            if source_path not in seen_sources:
                source_info = {
                    'filename': filename,
                    'path': source_path,
                    'similarity': doc['similarity']
                }

                # Add section info if available
                section = metadata.get('section_header')
                if section:
                    source_info['section'] = section

                sources.append(source_info)
                seen_sources.add(source_path)

        return sources

    def list_documents(self) -> List[str]:
        """List all indexed documents."""
        return self.vector_store.list_sources()

    def remove_document(self, file_path: str) -> bool:
        """Remove a document from the index."""
        try:
            source_path = str(Path(file_path).resolve())
            deleted_count = self.vector_store.delete_by_source(source_path)

            if deleted_count > 0:
                logger.info(
                    f"Removed {deleted_count} chunks for document: {file_path}")
                return True
            else:
                logger.warning(f"No chunks found for document: {file_path}")
                return False

        except Exception as e:
            logger.error(f"Error removing document {file_path}: {e}")
            return False

    def get_system_info(self) -> Dict[str, Any]:
        """Get information about the RAG system."""
        return {
            'vector_store': self.vector_store.get_collection_info(),
            'embedding_model': self.embedding_service.get_model_info(),
            'language_model': self.language_model.get_model_info(),
            'indexed_documents': len(self.list_documents())
        }

    def clear_index(self) -> bool:
        """Clear all documents from the index."""
        try:
            self.vector_store.clear_collection()
            logger.info("Index cleared successfully")
            return True
        except Exception as e:
            logger.error(f"Error clearing index: {e}")
            return False
