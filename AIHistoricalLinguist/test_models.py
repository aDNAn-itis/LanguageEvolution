#!/usr/bin/env python3
"""
Test script to verify LLM API connectivity and model names.
"""

import argparse
import logging
from llm_interface import LLMInterface, MODEL_ALIASES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_model(model_name: str, test_prompt: str = "Hello! Please respond with 'OK'."):
    """
    Test if a model is accessible and working.

    Args:
        model_name: Model to test
        test_prompt: Simple test prompt
    """
    logger.info(f"Testing model: {model_name}")

    try:
        llm = LLMInterface(model_name)
        logger.info("LLM interface initialized successfully")

        logger.info("Sending test prompt...")
        response = llm.generate(test_prompt, temperature=0.7, max_tokens=100)

        logger.info(f"SUCCESS! Model responded with: {response[:100]}...")
        return True

    except Exception as e:
        logger.error(f"FAILED! Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Test LLM API connectivity')
    parser.add_argument(
        'model',
        type=str,
        nargs='?',
        default=None,
        help='Model to test (optional, tests all common models if not specified)'
    )

    args = parser.parse_args()

    if args.model:
        # Test specific model
        test_model(args.model)
    else:
        # Test common models
        logger.info("Testing common models...")
        print("\nAvailable model aliases:")
        for alias, full_name in MODEL_ALIASES.items():
            print(f"  {alias:30} -> {full_name}")

        print("\nTesting models (this will only test models for which you have API keys):\n")

        test_models = [
            'claude-sonnet-4-20250514',
            'gemini-2.5-flash',
            'gpt-5-mini',
        ]

        results = {}
        for model in test_models:
            success = test_model(model)
            results[model] = success
            print()

        print("\n=== Summary ===")
        for model, success in results.items():
            status = "✓ OK" if success else "✗ FAILED"
            print(f"{status:10} {model}")


if __name__ == '__main__':
    main()
