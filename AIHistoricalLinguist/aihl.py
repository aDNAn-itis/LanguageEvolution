#!/usr/bin/env python3
"""
AI Historical Linguist: An agentic system for assessing morphological plausibility.

Two LLM experts (assessor and critic) engage in dialogue to evaluate whether
morphological paradigms look like they could have evolved naturally.
"""

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict

from llm_interface import LLMInterface
from prompts import (
    format_assessor_initial_prompt,
    format_critic_prompt,
    format_assessor_revision_prompt
)


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_jsonl(filepath: Path) -> List[Dict[str, Any]]:
    """Load data from a JSONL file."""
    logger.info(f"Loading data from {filepath}")
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    logger.info(f"Loaded {len(data)} entries")
    return data


def sample_paradigms(data: List[Dict[str, Any]],
                     samples_per_paradigm: int = 4,
                     max_paradigms: Optional[int] = None,
                     seed: Optional[int] = None) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Sample lexemes from paradigms, prioritizing frequent ones.

    Args:
        data: List of lexeme entries
        samples_per_paradigm: Number of samples per paradigm
        max_paradigms: Maximum number of paradigms to include (uses most frequent)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (sampled paradigms dict, statistics dict)
    """
    if seed is not None:
        random.seed(seed)

    # Group by paradigm and count frequencies
    paradigms = defaultdict(list)
    for entry in data:
        paradigm_num = entry.get('paradigm_number', 'Unknown')
        paradigms[paradigm_num].append(entry)

    # Sort paradigms by frequency (most common first)
    paradigm_counts = [(pnum, len(entries)) for pnum, entries in paradigms.items()]
    paradigm_counts.sort(key=lambda x: x[1], reverse=True)

    # Collect statistics
    stats = {
        'total_lexemes': len(data),
        'total_paradigms': len(paradigms),
        'paradigm_counts': {pnum: count for pnum, count in paradigm_counts}
    }

    # Select which paradigms to include
    if max_paradigms and len(paradigms) > max_paradigms:
        selected_paradigms = [pnum for pnum, _ in paradigm_counts[:max_paradigms]]
        logger.info(f"Limiting to {max_paradigms} most frequent paradigms out of {len(paradigms)} total")
        stats['sampled_paradigms'] = max_paradigms
    else:
        selected_paradigms = list(paradigms.keys())
        stats['sampled_paradigms'] = len(paradigms)

    # Sample from selected paradigms
    sampled = {}
    for paradigm_num in selected_paradigms:
        entries = paradigms[paradigm_num]
        n_samples = min(samples_per_paradigm, len(entries))
        sampled[paradigm_num] = random.sample(entries, n_samples)

    logger.info(f"Sampled {samples_per_paradigm} lexemes from {len(sampled)} paradigms")
    return sampled, stats


def parse_response(response: str) -> Tuple[str, int]:
    """
    Parse reasons and score from LLM response.

    Args:
        response: Raw LLM response

    Returns:
        Tuple of (reasons, score)
    """
    # Extract reasons
    reasons_match = re.search(r'<REASONS>(.*?)</REASONS>', response, re.DOTALL)
    reasons = reasons_match.group(1).strip() if reasons_match else ""

    # Extract score
    score_match = re.search(r'<SCORE>\s*(\d+)\s*</SCORE>', response, re.DOTALL)
    score = int(score_match.group(1)) if score_match else 0

    if not reasons or not score:
        logger.warning("Failed to parse complete response from LLM")

    return reasons, score


def estimate_prompt_length(paradigm_samples: Dict[str, List[Dict[str, Any]]],
                          stats: Optional[Dict[str, Any]] = None) -> int:
    """
    Estimate the length of the formatted prompt in characters.

    Args:
        paradigm_samples: Sampled paradigm data
        stats: Dataset statistics

    Returns:
        Estimated prompt length in characters
    """
    # Rough estimate based on paradigm samples
    estimated_length = 2000  # Base prompt text
    if stats:
        estimated_length += 500  # Stats section

    for paradigm_num, samples in paradigm_samples.items():
        estimated_length += 100  # Paradigm header
        for sample in samples:
            # Estimate based on forms, affixes, stem alternants
            estimated_length += len(str(sample.get('forms', [])))
            estimated_length += len(str(sample.get('affixes', [])))
            estimated_length += len(str(sample.get('stem_alternant_forms', [])))
            estimated_length += 200  # Other fields and formatting

    return estimated_length


def check_consensus(assessor_score: int, critic_score: int, threshold: int = 1) -> bool:
    """
    Check if assessor and critic have reached consensus.

    Args:
        assessor_score: Assessor's score
        critic_score: Critic's score
        threshold: Maximum difference for consensus

    Returns:
        True if consensus reached
    """
    return abs(assessor_score - critic_score) <= threshold


def run_dialogue(assessor_llm: LLMInterface,
                critic_llm: LLMInterface,
                paradigm_samples: Dict[str, List[Dict[str, Any]]],
                output_path: Path,
                max_steps: int = 5,
                is_dialect: bool = False,
                num_dialects: int = 1,
                max_tokens: int = 8192,
                temperature: float = 0.7,
                stats: Optional[Dict[str, Any]] = None,
                sampling_seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Run the iterative dialogue between assessor and critic.

    Args:
        assessor_llm: LLM interface for assessor
        critic_llm: LLM interface for critic
        paradigm_samples: Sampled paradigm data
        output_path: Path to write JSONL output incrementally
        max_steps: Maximum iterations
        is_dialect: Whether analyzing multiple dialects
        num_dialects: Number of dialects
        max_tokens: Maximum tokens for generation
        temperature: Temperature for generation
        stats: Dataset statistics to include in prompt
        sampling_seed: Random seed used to sample paradigms, recorded in output

    Returns:
        List of dialogue rounds
    """
    rounds = []

    # Helper function to write round to file
    def write_round(round_data: Dict[str, Any], output_file):
        """Write a single round to the output file."""
        output_file.write(json.dumps(round_data) + '\n')
        output_file.flush()  # Ensure it's written immediately
        logger.info(f"Round {round_data['round']} written to {output_path}")

    # Open output file for incremental writing
    output_file = open(output_path, 'w', encoding='utf-8')

    try:
        logger.info("NOTE: Results are written incrementally. If the process fails, check the output file for partial results.")

        # Initial assessment
        logger.info("=== Round 1: Initial Assessment ===")
        initial_prompt = format_assessor_initial_prompt(
            paradigm_samples,
            is_dialect=is_dialect,
            num_dialects=num_dialects,
            stats=stats
        )
        logger.info(f"Initial prompt length: {len(initial_prompt)} characters")
        logger.info("Assessor analyzing morphology...")
        assessor_response, assessor_usage = assessor_llm.generate(initial_prompt, temperature=temperature, max_tokens=max_tokens)
        assessor_reasons, assessor_score = parse_response(assessor_response)
        logger.info(f"Assessor score: {assessor_score}")

        # Critic response
        logger.info("Critic reviewing assessment...")
        critic_prompt = format_critic_prompt(initial_prompt, assessor_response)
        logger.info(f"Critic prompt length: {len(critic_prompt)} characters")
        critic_response, critic_usage = critic_llm.generate(critic_prompt, temperature=temperature, max_tokens=max_tokens)
        critic_reasons, critic_score = parse_response(critic_response)
        logger.info(f"Critic score: {critic_score}")

        # Record round 1
        round_data = {
            'round': 1,
            'sampling_seed': sampling_seed,
            'prompt': initial_prompt,
            'assessor_response': assessor_response,
            'assessor_rating': assessor_score,
            'assessor_input_tokens': assessor_usage['input_tokens'],
            'assessor_output_tokens': assessor_usage['output_tokens'],
            'critique': critic_response,
            'critic_rating': critic_score,
            'critic_input_tokens': critic_usage['input_tokens'],
            'critic_output_tokens': critic_usage['output_tokens'],
            'consensus': check_consensus(assessor_score, critic_score)
        }
        rounds.append(round_data)
        write_round(round_data, output_file)

        # Check for consensus
        if check_consensus(assessor_score, critic_score):
            logger.info("Consensus reached in round 1!")
            return rounds

        # Iterative rounds
        for round_num in range(2, max_steps + 1):
            logger.info(f"=== Round {round_num}: Revision ===")

            # Assessor revises
            logger.info("Assessor revising assessment...")
            revision_prompt = format_assessor_revision_prompt(
                initial_prompt,
                assessor_response,
                critic_response
            )
            assessor_response, assessor_usage = assessor_llm.generate(revision_prompt, temperature=temperature, max_tokens=max_tokens)
            assessor_reasons, assessor_score = parse_response(assessor_response)
            logger.info(f"Assessor revised score: {assessor_score}")

            # Critic responds
            logger.info("Critic reviewing revision...")
            critic_prompt = format_critic_prompt(initial_prompt, assessor_response)
            critic_response, critic_usage = critic_llm.generate(critic_prompt, temperature=temperature, max_tokens=max_tokens)
            critic_reasons, critic_score = parse_response(critic_response)
            logger.info(f"Critic score: {critic_score}")

            # Record round
            round_data = {
                'round': round_num,
                'sampling_seed': sampling_seed,
                'prompt': revision_prompt,
                'assessor_response': assessor_response,
                'assessor_rating': assessor_score,
                'assessor_input_tokens': assessor_usage['input_tokens'],
                'assessor_output_tokens': assessor_usage['output_tokens'],
                'critique': critic_response,
                'critic_rating': critic_score,
                'critic_input_tokens': critic_usage['input_tokens'],
                'critic_output_tokens': critic_usage['output_tokens'],
                'consensus': check_consensus(assessor_score, critic_score)
            }
            rounds.append(round_data)
            write_round(round_data, output_file)

            # Check for consensus
            if check_consensus(assessor_score, critic_score):
                logger.info(f"Consensus reached in round {round_num}!")
                break

        if not check_consensus(assessor_score, critic_score):
            logger.info(f"No consensus reached after {max_steps} rounds")

        return rounds

    finally:
        output_file.close()
        logger.info(f"Output file closed: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='AI Historical Linguist: Assess morphological plausibility'
    )
    parser.add_argument(
        '--assessor',
        type=str,
        default='gemini-2.5-flash',
        help='Model for assessor linguist (default: gemini-2.5-flash)'
    )
    parser.add_argument(
        '--critic',
        type=str,
        default='gemini-2.5-flash',
        help='Model for critic linguist (default: gemini-2.5-flash)'
    )
    parser.add_argument(
        '--data',
        type=str,
        nargs='+',
        required=True,
        help='Path(s) to JSONL data file(s)'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output JSONL file path'
    )
    parser.add_argument(
        '--max-steps',
        type=int,
        default=5,
        help='Maximum dialogue iterations (default: 5)'
    )
    parser.add_argument(
        '--samples-per-paradigm',
        type=int,
        default=4,
        help='Number of samples per paradigm (default: 4)'
    )
    parser.add_argument(
        '--max-paradigms',
        type=int,
        default=None,
        help='Maximum number of paradigms to include (uses most frequent, default: all)'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=8192,
        help='Maximum tokens for LLM generation (default: 8192)'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.7,
        help='Temperature for LLM generation (default: 0.7)'
    )
    parser.add_argument(
        '--sampling-seed',
        type=int,
        default=None,
        help=(
            'Random seed for paradigm sampling. Defaults to the historical '
            'behavior: the total number of input lexemes.'
        )
    )

    args = parser.parse_args()

    # Load data from all files
    all_data = []
    is_dialect = len(args.data) > 1
    for data_file in args.data:
        data = load_jsonl(Path(data_file))
        # Add dialect information if multiple files
        if is_dialect:
            dialect_name = Path(data_file).stem
            for entry in data:
                entry['dialect'] = dialect_name
        all_data.extend(data)

    # Set seed based on total data length for backward-compatible reproducibility
    seed = args.sampling_seed if args.sampling_seed is not None else len(all_data)
    logger.info(f"Using sampling seed: {seed}")

    # Sample paradigms
    paradigm_samples, stats = sample_paradigms(
        all_data,
        samples_per_paradigm=args.samples_per_paradigm,
        max_paradigms=args.max_paradigms,
        seed=seed
    )

    logger.info(f"Dataset stats: {stats['total_lexemes']} lexemes, {stats['total_paradigms']} paradigms")

    # Check prompt length and adjust if needed
    MAX_PROMPT_LENGTH = 70000  # Safe threshold based on user feedback
    estimated_length = estimate_prompt_length(paradigm_samples, stats)
    logger.info(f"Estimated initial prompt length: {estimated_length} characters")

    if estimated_length > MAX_PROMPT_LENGTH:
        logger.warning(f"Prompt length ({estimated_length}) exceeds safe threshold ({MAX_PROMPT_LENGTH})")
        logger.warning("Automatically reducing paradigm count...")

        # Iteratively reduce paradigms until under threshold
        max_paradigms_adjusted = len(paradigm_samples)
        while estimated_length > MAX_PROMPT_LENGTH and max_paradigms_adjusted > 5:
            max_paradigms_adjusted = max(5, int(max_paradigms_adjusted * 0.7))  # Reduce by 30%
            paradigm_samples, stats = sample_paradigms(
                all_data,
                samples_per_paradigm=args.samples_per_paradigm,
                max_paradigms=max_paradigms_adjusted,
                seed=seed
            )
            estimated_length = estimate_prompt_length(paradigm_samples, stats)
            logger.info(f"Reduced to {max_paradigms_adjusted} paradigms, new estimated length: {estimated_length}")

        if estimated_length > MAX_PROMPT_LENGTH:
            logger.warning("Could not reduce prompt below threshold, proceeding anyway...")
        else:
            logger.info(f"Successfully reduced prompt to {estimated_length} characters")

    # Initialize LLMs
    logger.info(f"Initializing assessor: {args.assessor}")
    assessor_llm = LLMInterface(args.assessor)

    logger.info(f"Initializing critic: {args.critic}")
    critic_llm = LLMInterface(args.critic)

    # Prepare output path
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Run dialogue (writes incrementally to output file)
    logger.info("Starting dialogue...")
    logger.info(f"Results will be written incrementally to {output_path}")
    rounds = run_dialogue(
        assessor_llm,
        critic_llm,
        paradigm_samples,
        output_path,
        max_steps=args.max_steps,
        is_dialect=is_dialect,
        num_dialects=len(args.data),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stats=stats,
        sampling_seed=seed
    )

    # Print summary
    final_round = rounds[-1]
    logger.info("=== Final Summary ===")
    logger.info(f"Total rounds: {len(rounds)}")
    logger.info(f"Consensus reached: {final_round['consensus']}")
    logger.info(f"Final assessor score: {final_round['assessor_rating']}")
    logger.info(f"Final critic score: {final_round['critic_rating']}")


if __name__ == '__main__':
    main()
