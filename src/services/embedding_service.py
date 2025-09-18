"""Embedding service for text vectorization."""

import os
import logging
from typing import List, Optional, Union
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings using sentence transformers."""

    def __init__(self, config: dict):
        self.model_name = config.get('name', 'all-MiniLM-L6-v2')
        self.device = self._determine_device(config.get('device', 'auto'))
        self.normalize_embeddings = config.get('normalize_embeddings', True)
        self.model = None
        self._load_model()

    def _determine_device(self, device_config: str) -> str:
        """Determine the best device to use."""
        if device_config == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return 'mps'
            else:
                return 'cpu'
        return device_config

    def _load_model(self) -> None:
        """Load the sentence transformer model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
            logger.info(
                f"Embedding model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            raise

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        embeddings = self.embed_texts([text])
        if embeddings:
            embedding = embeddings[0]
            # Ensure we return a numpy array
            return np.array(embedding) if not isinstance(embedding, np.ndarray) else embedding
        return np.array([])

    def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        try:
            # Filter out empty texts
            valid_texts = [text.strip() for text in texts if text.strip()]
            if not valid_texts:
                logger.warning("No valid texts to embed")
                return []

            # Generate embeddings
            embeddings = self.model.encode(
                valid_texts,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=len(valid_texts) > 10,
                convert_to_numpy=True
            )

            logger.debug(f"Generated embeddings for {len(valid_texts)} texts")
            # Always return a list of numpy arrays for consistency
            if isinstance(embeddings, np.ndarray):
                if embeddings.ndim == 1:
                    # Single embedding
                    return [embeddings]
                else:
                    # Multiple embeddings
                    return [np.array(emb) for emb in embeddings]
            else:
                # Already a list or similar
                return [np.array(emb) for emb in embeddings]

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query (same as embed_text but semantically clear)."""
        embedding = self.embed_text(query)
        # Ensure we return a numpy array, not a list
        return np.array(embedding) if not isinstance(embedding, np.ndarray) else embedding

    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        if not self.model:
            return {}

        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_seq_length': getattr(self.model, 'max_seq_length', 'unknown'),
            'embedding_dimension': self.model.get_sentence_embedding_dimension(),
            'normalize_embeddings': self.normalize_embeddings
        }

    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings."""
        try:
            # Ensure embeddings are numpy arrays
            emb1 = np.array(embedding1)
            emb2 = np.array(embedding2)

            # Calculate cosine similarity
            dot_product = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)

            if norm1 == 0 or norm2 == 0:
                return 0.0

            return float(dot_product / (norm1 * norm2))

        except Exception as e:
            logger.error(f"Error calculating similarity: {e}")
            return 0.0

    def batch_similarities(
        self,
        query_embedding: np.ndarray,
        embeddings: List[np.ndarray]
    ) -> List[float]:
        """Calculate similarities between a query and multiple embeddings."""
        similarities = []
        for embedding in embeddings:
            sim = self.similarity(query_embedding, embedding)
            similarities.append(sim)
        return similarities
