"""
LLM interface for AI Historical Linguist.
Supports multiple foundation models via their respective APIs.
"""

import os
import logging
from typing import Optional, Dict, Any
import anthropic
import google.generativeai as genai
from openai import OpenAI


logger = logging.getLogger(__name__)


# Model name mappings for common aliases
MODEL_ALIASES = {
    'claude-sonnet-4': 'claude-sonnet-4-20250514',
    'claude-opus-4': 'claude-opus-4-6',
    'claude-haiku-4': 'claude-haiku-4-5-20251001',
    'gemini-2.5-flash': 'gemini-2.5-flash',
    'gemini-2.5-pro': 'gemini-2.5-pro',
    'gpt-5': 'gpt-5',
    'gpt-5-mini': 'gpt-5-mini',
}


def normalize_model_name(model_name: str) -> str:
    """Normalize model name using aliases if available."""
    return MODEL_ALIASES.get(model_name, model_name)


class LLMInterface:
    """Interface for interacting with various foundation models."""

    def __init__(self, model_name: str):
        """
        Initialize LLM interface.

        Args:
            model_name: Name of the model (e.g., 'claude-sonnet-4', 'gpt-5', 'gemini-2.5-flash')
        """
        self.model_name = normalize_model_name(model_name)
        if self.model_name != model_name:
            logger.info(f"Normalized model name: {model_name} -> {self.model_name}")
        logger.info(f"Initializing LLM with model: {self.model_name}")
        self.client = self._setup_client()

    def _setup_client(self):
        """Set up the appropriate client based on model name."""
        if "claude" in self.model_name.lower():
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY environment variable not set")
            return anthropic.Anthropic(api_key=api_key)

        elif "gpt" in self.model_name.lower():
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            return OpenAI(api_key=api_key)

        elif "gemini" in self.model_name.lower():
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not set")
            genai.configure(api_key=api_key)
            return genai.GenerativeModel(self.model_name)

        else:
            raise ValueError(f"Unsupported model: {self.model_name}")

    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 8192) -> str:
        """
        Generate a response from the LLM.

        Args:
            prompt: The prompt to send to the model
            temperature: Temperature for generation
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response
        """
        logger.debug(f"Generating with {self.model_name}, temp={temperature}")

        if "claude" in self.model_name.lower():
            return self._generate_claude(prompt, temperature, max_tokens)
        elif "gpt" in self.model_name.lower():
            return self._generate_openai(prompt, temperature, max_tokens)
        elif "gemini" in self.model_name.lower():
            return self._generate_gemini(prompt, temperature, max_tokens)

    def _generate_claude(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Generate using Anthropic Claude."""
        try:
            message = self.client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return message.content[0].text
        except Exception as e:
            logger.error(f"Claude API error: {e}")
            logger.error(f"Model: {self.model_name}")
            logger.error(f"Prompt length: {len(prompt)} characters")
            logger.error(f"Max tokens: {max_tokens}, Temperature: {temperature}")
            raise

    def _generate_openai(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Generate using OpenAI GPT."""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            logger.error(f"Model: {self.model_name}")
            logger.error(f"Prompt length: {len(prompt)} characters")
            logger.error(f"Max tokens: {max_tokens}, Temperature: {temperature}")
            raise

    def _generate_gemini(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Generate using Google Gemini."""
        try:
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens
            )
            response = self.client.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            logger.error(f"Model: {self.model_name}")
            logger.error(f"Prompt length: {len(prompt)} characters")
            logger.error(f"Max tokens: {max_tokens}, Temperature: {temperature}")
            raise
