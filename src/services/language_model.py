"""Language model service for text generation."""

import logging
from typing import Dict, Any, Optional, List
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
    BitsAndBytesConfig
)

logger = logging.getLogger(__name__)


class LanguageModelService:
    """Service for text generation using TinyLlama model."""

    def __init__(self, config: Dict[str, Any]):
        self.model_name = config.get(
            'name', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0')
        self.device = self._determine_device(config.get('device', 'auto'))
        self.max_length = config.get('max_length', 2048)
        self.temperature = config.get('temperature', 0.7)
        self.top_p = config.get('top_p', 0.9)
        self.do_sample = config.get('do_sample', True)

        self.tokenizer = None
        self.model = None
        self.generator = None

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
        """Load the language model and tokenizer."""
        try:
            logger.info(f"Loading language model: {self.model_name}")

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )

            # Set pad token if not available
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Configure model loading options
            model_kwargs = {
                'trust_remote_code': True,
                'torch_dtype': torch.float16 if self.device != 'cpu' else torch.float32,
            }

            # For CPU, we might want to use less memory
            if self.device == 'cpu':
                model_kwargs['torch_dtype'] = torch.float32
            else:
                # For GPU, enable memory optimization
                model_kwargs['device_map'] = 'auto'
                model_kwargs['low_cpu_mem_usage'] = True

            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )

            # Move to device if not using device_map
            if 'device_map' not in model_kwargs:
                self.model = self.model.to(self.device)

            # Create generation pipeline
            self.generator = pipeline(
                'text-generation',
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == 'cuda' else -1,
                torch_dtype=torch.float16 if self.device != 'cpu' else torch.float32
            )

            logger.info(f"Language model loaded successfully on {self.device}")

        except Exception as e:
            logger.error(f"Error loading language model: {e}")
            raise

    def generate_response(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None
    ) -> str:
        """Generate response for the given prompt."""
        try:
            # Use provided parameters or defaults
            max_tokens = max_new_tokens or 512
            temp = temperature if temperature is not None else self.temperature
            top_p_val = top_p if top_p is not None else self.top_p

            # Prepare generation parameters
            generation_kwargs = {
                'max_new_tokens': max_tokens,
                'temperature': temp,
                'top_p': top_p_val,
                'do_sample': self.do_sample,
                'pad_token_id': self.tokenizer.eos_token_id,
                'eos_token_id': self.tokenizer.eos_token_id,
                'return_full_text': False
            }

            # Add stop sequences if provided
            if stop_sequences:
                generation_kwargs['stop_sequence'] = stop_sequences

            # Generate response
            result = self.generator(prompt, **generation_kwargs)

            if result and len(result) > 0:
                response = result[0]['generated_text'].strip()

                # Clean up response
                response = self._post_process_response(
                    response, stop_sequences)

                logger.debug(f"Generated response length: {len(response)}")
                return response
            else:
                logger.warning("No response generated")
                return "I apologize, but I couldn't generate a response."

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I apologize, but I encountered an error while generating a response."

    def _post_process_response(self, response: str, stop_sequences: Optional[List[str]] = None) -> str:
        """Post-process the generated response."""
        # Remove any stop sequences that might have leaked through
        if stop_sequences:
            for stop_seq in stop_sequences:
                if stop_seq in response:
                    response = response.split(stop_seq)[0]

        # Clean up common issues
        response = response.strip()

        # Remove incomplete sentences at the end
        if response and not response.endswith(('.', '!', '?', ':')):
            # Find the last complete sentence
            last_punct = max(
                response.rfind('.'),
                response.rfind('!'),
                response.rfind('?')
            )
            # Only if it's not cutting too much
            if last_punct > len(response) * 0.7:
                response = response[:last_punct + 1]

        return response

    def format_prompt_with_context(
        self,
        query: str,
        context: str,
        template: Optional[str] = None
    ) -> str:
        """Format prompt with retrieved context using a template."""
        if template is None:
            template = """Context information is below.
---------------------
{context}
---------------------
Given the context information and not prior knowledge, answer the query.
Query: {query}
Answer:"""

        formatted_prompt = template.format(context=context, query=query)

        # Ensure prompt fits within model's context window
        max_tokens = self.max_length - 512  # Reserve space for generation

        if self.tokenizer:
            tokens = self.tokenizer.encode(formatted_prompt)
            if len(tokens) > max_tokens:
                # Truncate context to fit
                context_template = template.split('{context}')
                prefix = context_template[0]
                suffix = context_template[1].format(query=query)

                prefix_tokens = self.tokenizer.encode(prefix)
                suffix_tokens = self.tokenizer.encode(suffix)

                available_tokens = max_tokens - \
                    len(prefix_tokens) - len(suffix_tokens)

                # Truncate context
                context_tokens = self.tokenizer.encode(
                    context)[:available_tokens]
                truncated_context = self.tokenizer.decode(
                    context_tokens, skip_special_tokens=True)

                formatted_prompt = template.format(
                    context=truncated_context, query=query)
                logger.warning("Prompt truncated to fit context window")

        return formatted_prompt

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if not self.model:
            return {}

        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_length': self.max_length,
            'temperature': self.temperature,
            'top_p': self.top_p,
            'do_sample': self.do_sample,
            'model_size': f"{sum(p.numel() for p in self.model.parameters()):,} parameters" if self.model else "unknown"
        }
