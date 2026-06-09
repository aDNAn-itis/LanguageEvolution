#!/usr/bin/env python3
"""
Plot Celtic mutation statistics from simulation output.

Creates four plots (2x2 grid):
- Top row: Brythonic component (ratio and proportion of agents)
- Bottom row: Goidelic component (ratio and proportion of agents)
Each plot shows different Tags for that component.
"""

import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_celtic_stats(input_file, output_file=None, title=None):
    """
    Generate four plots from Celtic simulation statistics (2x2 grid).

    Args:
        input_file: Path to input CSV file
        output_file: Path to output PDF file (default: input with .csv -> .pdf)
        title: Title for the plots (default: basename of input file)
    """
    # Set defaults
    if output_file is None:
        output_file = input_file.replace('.csv', '.pdf')

    if title is None:
        title = Path(input_file).stem

    # Read the CSV file
    df = pd.read_csv(input_file)

    # Split data by component
    df_brythonic = df[df['Component'] == 'brythonic']
    df_goidelic = df[df['Component'] == 'goidelic']

    # Create figure with 2x2 subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')

    # Plot 1: Brythonic - Ratio of Forms with Change
    for tag, tag_data in df_brythonic.groupby('Tag'):
        ax1.plot(tag_data['Tick'], tag_data['Ratio'],
                marker='o', markersize=3, label=tag, linewidth=1.5)
    ax1.set_xlabel('Tick')
    ax1.set_ylabel('Ratio of Forms with Change')
    ax1.set_title('Brythonic: Forms with Change')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Brythonic - Proportion of Agents with Change
    for tag, tag_data in df_brythonic.groupby('Tag'):
        ax2.plot(tag_data['Tick'], tag_data['Prop. Agents'],
                marker='o', markersize=3, label=tag, linewidth=1.5)
    ax2.set_xlabel('Tick')
    ax2.set_ylabel('Proportion of Agents with Change')
    ax2.set_title('Brythonic: Agents with Change')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Goidelic - Ratio of Forms with Change
    for tag, tag_data in df_goidelic.groupby('Tag'):
        ax3.plot(tag_data['Tick'], tag_data['Ratio'],
                marker='o', markersize=3, label=tag, linewidth=1.5)
    ax3.set_xlabel('Tick')
    ax3.set_ylabel('Ratio of Forms with Change')
    ax3.set_title('Goidelic: Forms with Change')
    ax3.legend(loc='best', fontsize=9)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Goidelic - Proportion of Agents with Change
    for tag, tag_data in df_goidelic.groupby('Tag'):
        ax4.plot(tag_data['Tick'], tag_data['Prop. Agents'],
                marker='o', markersize=3, label=tag, linewidth=1.5)
    ax4.set_xlabel('Tick')
    ax4.set_ylabel('Proportion of Agents with Change')
    ax4.set_title('Goidelic: Agents with Change')
    ax4.legend(loc='best', fontsize=9)
    ax4.grid(True, alpha=0.3)

    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(output_file, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Plot Celtic mutation statistics from simulation output.'
    )
    parser.add_argument(
        '--input',
        required=True,
        help='Input CSV file path'
    )
    parser.add_argument(
        '--plot',
        help='Output plot file path (default: input file with .csv replaced by .pdf)'
    )
    parser.add_argument(
        '--title',
        help='Plot title (default: basename of input file without extension)'
    )

    args = parser.parse_args()

    # Verify input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found")
        return 1

    # Generate plots
    plot_celtic_stats(args.input, args.plot, args.title)
    return 0


if __name__ == '__main__':
    exit(main())
