#!/usr/bin/env python3
"""
Utility to view AI Historical Linguist results in a readable format.
"""

import argparse
import json
from pathlib import Path


def view_results(filepath: Path, round_num: int = None):
    """
    Display results from AIHL output file.

    Args:
        filepath: Path to output JSONL file
        round_num: Specific round to display (None = all rounds)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        rounds = [json.loads(line) for line in f]

    if round_num is not None:
        rounds = [r for r in rounds if r['round'] == round_num]

    for round_data in rounds:
        print("=" * 80)
        print(f"ROUND {round_data['round']}")
        print("=" * 80)

        print("\n--- ASSESSOR RESPONSE ---")
        print(round_data['assessor_response'])
        print(f"\nAssessor Rating: {round_data['assessor_rating']}/4")

        print("\n--- CRITIC RESPONSE ---")
        print(round_data['critique'])
        print(f"\nCritic Rating: {round_data['critic_rating']}/4")

        print(f"\nConsensus: {'YES' if round_data['consensus'] else 'NO'}")
        print()

    # Print summary
    if rounds:
        final = rounds[-1]
        print("=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"Total rounds: {len(rounds)}")
        print(f"Final consensus: {'YES' if final['consensus'] else 'NO'}")
        print(f"Final scores: Assessor={final['assessor_rating']}, Critic={final['critic_rating']}")


def main():
    parser = argparse.ArgumentParser(
        description='View AI Historical Linguist results'
    )
    parser.add_argument(
        'results_file',
        type=str,
        help='Path to JSONL results file'
    )
    parser.add_argument(
        '-r', '--round',
        type=int,
        default=None,
        help='Show specific round only'
    )

    args = parser.parse_args()
    view_results(Path(args.results_file), args.round)


if __name__ == '__main__':
    main()
