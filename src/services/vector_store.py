"""Vector store service using ChromaDB."""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-based vector store for document embeddings."""

    def __init__(self, config: dict):
        self.persist_directory = config.get(
            'persist_directory', './data/chromadb')
        self.collection_name = config.get('collection_name', 'rag_documents')
        self.distance_metric = config.get('distance_metric', 'cosine')

        self.client = None
        self.collection = None
        self._initialize_database()

    def _initialize_database(self) -> None:
        """Initialize ChromaDB client and collection."""
        try:
            # Create persist directory if it doesn't exist
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )

            # Get or create collection
            try:
                # Try to get existing collection first
                self.collection = self.client.get_collection(
                    name=self.collection_name
                )
                logger.info(
                    f"Loaded existing collection: {self.collection_name}")
            except ValueError:
                # Collection doesn't exist, create it
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": self.distance_metric}
                )
                logger.info(f"Created new collection: {self.collection_name}")

        except Exception as e:
            logger.error(f"Error initializing vector database: {e}")
            raise

    def add_documents(
        self,
        embeddings: List[List[float]],
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        ids: List[str]
    ) -> None:
        """Add documents to the vector store."""
        try:
            if not embeddings or not texts:
                logger.warning("No documents to add")
                return

            # Ensure all lists have the same length
            if not (len(embeddings) == len(texts) == len(metadatas) == len(ids)):
                raise ValueError("All input lists must have the same length")

            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )

            logger.info(f"Added {len(texts)} documents to vector store")

        except Exception as e:
            logger.error(f"Error adding documents to vector store: {e}")
            raise

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        try:
            # Prepare where clause for filtering
            where_clause = filter_metadata if filter_metadata else None

            # Perform search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause,
                include=['documents', 'metadatas', 'distances']
            )

            # Format results
            formatted_results = []
            if results and results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    result = {
                        'text': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i] if results['metadatas'][0] else {},
                        'distance': results['distances'][0][i] if results['distances'][0] else 0.0,
                        'similarity': 1 - results['distances'][0][i] if results['distances'][0] else 1.0
                    }
                    formatted_results.append(result)

            logger.debug(f"Found {len(formatted_results)} similar documents")
            return formatted_results

        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            return []

    def search_by_text(
        self,
        query_text: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search using text query (requires embedding service)."""
        # This method should be called from the main RAG system
        # which has access to the embedding service
        raise NotImplementedError("Use search() with pre-computed embeddings")

    def delete_by_source(self, source: str) -> int:
        """Delete all documents from a specific source."""
        try:
            # Get all documents with this source
            results = self.collection.get(
                where={"source": source},
                include=['ids']
            )

            if results and results['ids']:
                # Delete documents
                self.collection.delete(ids=results['ids'])
                deleted_count = len(results['ids'])
                logger.info(
                    f"Deleted {deleted_count} documents from source: {source}")
                return deleted_count
            else:
                logger.info(f"No documents found for source: {source}")
                return 0

        except Exception as e:
            logger.error(f"Error deleting documents from source {source}: {e}")
            return 0

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        try:
            count = self.collection.count()
            return {
                'name': self.collection_name,
                'count': count,
                'distance_metric': self.distance_metric,
                'persist_directory': self.persist_directory
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {}

    def list_sources(self) -> List[str]:
        """List all unique sources in the collection."""
        try:
            # Get all metadata
            results = self.collection.get(include=['metadatas'])

            sources = set()
            if results and results['metadatas']:
                for metadata in results['metadatas']:
                    if metadata and 'source' in metadata:
                        sources.add(metadata['source'])

            return sorted(list(sources))

        except Exception as e:
            logger.error(f"Error listing sources: {e}")
            return []

    def clear_collection(self) -> None:
        """Clear all documents from the collection."""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.distance_metric}
            )
            logger.info(f"Cleared collection: {self.collection_name}")

        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            raise
