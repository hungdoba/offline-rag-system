"""Configuration management for the RAG application."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages application configuration from YAML files and environment variables."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = Path(config_path)
        self._config = {}
        self.load_config()

    def load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self._config = yaml.safe_load(f) or {}
                logger.info(f"Configuration loaded from {self.config_path}")
            else:
                logger.warning(
                    f"Configuration file not found: {self.config_path}")
                self._config = self._get_default_config()
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            self._config = self._get_default_config()

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation (e.g., 'models.language_model.name')."""
        keys = key.split('.')
        value = self._config

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            # Try environment variable override
            env_key = f"RAG_{key.upper().replace('.', '_')}"
            env_value = os.getenv(env_key)
            if env_value is not None:
                return env_value
            return default

    def set(self, key: str, value: Any) -> None:
        """Set configuration value using dot notation."""
        keys = key.split('.')
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def save_config(self) -> None:
        """Save current configuration to file."""
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {self.config_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")

    def get_model_config(self) -> Dict[str, Any]:
        """Get model-specific configuration."""
        return self.get('models', {})

    def get_processing_config(self) -> Dict[str, Any]:
        """Get document processing configuration."""
        return self.get('document_processing', {})

    def get_retrieval_config(self) -> Dict[str, Any]:
        """Get retrieval configuration."""
        return self.get('retrieval', {})

    def get_generation_config(self) -> Dict[str, Any]:
        """Get generation configuration."""
        return self.get('generation', {})

    @staticmethod
    def _get_default_config() -> Dict[str, Any]:
        """Get default configuration if file is not available."""
        return {
            'models': {
                'language_model': {
                    'name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
                    'device': 'auto',
                    'max_length': 2048,
                    'temperature': 0.7
                },
                'embedding_model': {
                    'name': 'all-MiniLM-L6-v2',
                    'device': 'auto',
                    'normalize_embeddings': True
                }
            },
            'document_processing': {
                'chunk_size': 500,
                'chunk_overlap': 50,
                'min_chunk_size': 100
            },
            'vector_database': {
                'persist_directory': './data/chromadb',
                'collection_name': 'rag_documents'
            },
            'retrieval': {
                'top_k': 3,
                'similarity_threshold': 0.3
            },
            'generation': {
                'max_new_tokens': 512
            },
            'app': {
                'log_level': 'INFO'
            }
        }


# Global configuration instance
config = ConfigManager()
