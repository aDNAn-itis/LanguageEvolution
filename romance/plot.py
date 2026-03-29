#!/usr/bin/env python3
"""
Plot Romance language evolution data showing proportions of forms over time.
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def parse_stats_line(line):
    """
    Parse a line from stats.txt.

    Example line:
    6       ambul/1 22: aaaaaaaaaaaa, 11: aaavvavvvvvv, 6: R_vvraavaaaaaa, 1: vvvvvvvvvvvv  French

    Returns:
        tuple: (tick, lexeme, pattern_counts, language)
        where pattern_counts is a dict {pattern: count}
    """
    # Strip whitespace
    line = line.strip()
    if not line:
        return None

    # Split by whitespace
    parts = line.split()

    if len(parts) < 3:
        return None

    # First part is tick (may have "FINAL" prefix)
    tick_str = parts[0]
    if tick_str.startswith("FINAL"):
        tick_str = parts[1]
        parts = parts[1:]  # Shift parts

    try:
        tick = int(tick_str)
    except ValueError:
        return None

    # Second part is lexeme
    lexeme = parts[1]

    # Last part is language
    language = parts[-1]

    # Middle parts are pattern counts in format "count: pattern"
    # They're comma-separated but may span multiple parts
    middle_text = " ".join(parts[2:-1])

    # Parse pattern counts
    pattern_counts = {}
    # Split by commas
    items = middle_text.split(",")
    for item in items:
        item = item.strip()
        if not item:
            continue
        # Match "count: pattern"
        match = re.match(r'(\d+):\s*(.+)', item)
        if match:
            count = int(match.group(1))
            pattern = match.group(2).strip()
            pattern_counts[pattern] = count

    return (tick, lexeme, pattern_counts, language)


def load_data(filepath):
    """
    Load and parse the stats file.

    Returns:
        list of tuples: [(tick, lexeme, pattern_counts, language), ...]
    """
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            parsed = parse_stats_line(line)
            if parsed:
                data.append(parsed)
    return data


def apply_language_renaming(data):
    """
    Apply language renaming rule:
    - Before "Italian" appears, call it "Romance"
    - After "Italian" appears, "French" can be called "French"
    """
    # Find first tick where Italian appears
    italian_first_tick = None
    for tick, lexeme, pattern_counts, language in data:
        if language == "Italian":
            if italian_first_tick is None or tick < italian_first_tick:
                italian_first_tick = tick

    # Rename languages
    renamed_data = []
    for tick, lexeme, pattern_counts, language in data:
        if italian_first_tick is not None and tick < italian_first_tick:
            # Before Italian appears
            if language == "French":
                language = "Romance"
        renamed_data.append((tick, lexeme, pattern_counts, language))

    return renamed_data


def compute_proportions(data):
    """
    Compute proportions of each pattern for each (tick, lexeme, language).

    Returns:
        dict: {(lexeme, language): {tick: {pattern: proportion}}}
    """
    result = defaultdict(lambda: defaultdict(dict))

    for tick, lexeme, pattern_counts, language in data:
        total = sum(pattern_counts.values())
        if total > 0:
            proportions = {pattern: count / total for pattern, count in pattern_counts.items()}
            result[(lexeme, language)][tick] = proportions

    return result


def plot_data(proportions_data, output_path):
    """
    Create plots showing proportions over time.

    Args:
        proportions_data: dict from compute_proportions
        output_path: path to save the plot
    """
    # Get all unique (lexeme, language) combinations
    # Sort with Romance before other languages (for same lexeme)
    def sort_key(item):
        lexeme, language = item
        # Romance should come first (0), then other languages (1)
        priority = 0 if language == "Romance" else 1
        return (lexeme, priority, language)

    lexeme_langs = sorted(proportions_data.keys(), key=sort_key)

    if not lexeme_langs:
        print("No data to plot")
        return

    # Determine layout
    n_plots = len(lexeme_langs)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols

    # Create figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_rows > 1 else axes

    # Helper function to determine if a pattern should be highlighted in red
    def should_highlight(pattern, language):
        """Return True if this pattern-language combination should be red."""
        # Any language: R_vvvaavaaaaaa -> red
        if pattern == "R_vvvaavaaaaaa":
            return True
        # French: iiiiiiiiiiii -> red
        if language == "French" and pattern == "iiiiiiiiiiii":
            return True
        # Italian or Romance: R_iii00i000000 -> red
        if language in ["Italian", "Romance"] and pattern == "R_iii00i000000":
            return True
        return False

    # Plot each lexeme-language combination
    for idx, (lexeme, language) in enumerate(lexeme_langs):
        ax = axes[idx]
        tick_data = proportions_data[(lexeme, language)]

        # Get all ticks and patterns
        ticks = sorted(tick_data.keys())
        all_patterns = set()
        for proportions in tick_data.values():
            all_patterns.update(proportions.keys())
        all_patterns = sorted(all_patterns)

        # Set up color cycle (excluding red and orange to avoid confusion)
        default_colors = ['#1f77b4', '#2ca02c', '#9467bd', '#8c564b',
                         '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        color_idx = 0

        # Plot each pattern as a line
        for pattern in all_patterns:
            y_values = [tick_data[tick].get(pattern, 0) for tick in ticks]

            # Determine color
            if should_highlight(pattern, language):
                color = 'red'
                linewidth = 4
            else:
                color = default_colors[color_idx % len(default_colors)]
                color_idx += 1
                linewidth = 2

            ax.plot(ticks, y_values, marker='o', markersize=3, label=pattern,
                   color=color, linewidth=linewidth)

        ax.set_xlabel('Tick')
        ax.set_ylabel('Proportion')
        ax.set_title(f'{lexeme} - {language}')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.05)

        # Add legend if there are patterns
        if all_patterns:
            ax.legend(loc='best', fontsize=8)

    # Hide unused subplots
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)

    # Count how many times red curve is highest at final tick in rightmost 2 plots per row
    red_highest_count = 0
    ambulare_red_highest_count = 0
    both_red_highest_count = 0  # Count rows where BOTH rightmost panels have red highest

    for row_idx in range(n_rows):
        # Get the rightmost two plot indices for this row
        row_start = row_idx * n_cols
        row_end = min(row_start + n_cols, n_plots)

        # Only consider the rightmost two plots in this row
        rightmost_indices = []
        if row_end - row_start >= 2:
            rightmost_indices = [row_end - 2, row_end - 1]
        elif row_end - row_start == 1:
            rightmost_indices = [row_end - 1]

        # Track red highest for this row's rightmost panels
        row_red_count = 0

        for plot_idx in rightmost_indices:
            lexeme, language = lexeme_langs[plot_idx]
            tick_data = proportions_data[(lexeme, language)]

            if not tick_data:
                continue

            # Get final tick
            final_tick = max(tick_data.keys())
            final_proportions = tick_data[final_tick]

            if not final_proportions:
                continue

            # Find which pattern has the highest proportion at final tick
            max_pattern = max(final_proportions.items(), key=lambda x: x[1])
            max_pattern_name = max_pattern[0]

            # Check if this pattern should be highlighted (red)
            if should_highlight(max_pattern_name, language):
                red_highest_count += 1
                row_red_count += 1
                # Also count if this is an ambulare plot
                if 'ambul' in lexeme.lower():
                    ambulare_red_highest_count += 1

        # For rows after the first (ambulare) row, count if BOTH rightmost panels have red highest
        if row_idx > 0 and len(rightmost_indices) == 2 and row_red_count == 2:
            both_red_highest_count += 1

    # Add summary at the top
    fig.suptitle(f'Red curve highest at final tick (rightmost 2 plots per row): {red_highest_count} | Ambulare: {ambulare_red_highest_count} | Both red (non-ambulare rows): {both_red_highest_count}',
                 fontsize=14, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {output_path}")
    print(f"Red curve highest at final tick (rightmost 2 plots per row): {red_highest_count}")
    print(f"Red curve highest at final tick (ambulare plots): {ambulare_red_highest_count}")
    print(f"BOTH rightmost panels red highest (non-ambulare rows): {both_red_highest_count}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Plot Romance language evolution data showing proportions of forms over time.'
    )
    parser.add_argument(
        'stats_file',
        type=str,
        help='Path to stats.txt file'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output plot filename (default: stats_plot.pdf in same directory as input)'
    )
    parser.add_argument(
        '-f', '--format',
        type=str,
        choices=['pdf', 'png'],
        default=None,
        help='Output format: pdf or png (default: auto-detect from filename, or pdf)'
    )

    args = parser.parse_args()

    # Determine output path and format
    if args.output:
        output_path = Path(args.output)
        # Detect format from extension if not explicitly specified
        if args.format:
            # Use specified format, potentially changing extension
            if not str(output_path).endswith(f'.{args.format}'):
                output_path = output_path.with_suffix(f'.{args.format}')
        else:
            # Auto-detect from extension
            if output_path.suffix.lower() not in ['.pdf', '.png']:
                # No recognized extension, add default
                output_path = output_path.with_suffix('.pdf')
    else:
        input_path = Path(args.stats_file)
        # Use specified format or default to pdf
        fmt = args.format if args.format else 'pdf'
        output_path = input_path.parent / f'stats_plot.{fmt}'

    # Load data
    print(f"Loading data from {args.stats_file}...")
    data = load_data(args.stats_file)
    print(f"Loaded {len(data)} data points")

    # Apply language renaming
    data = apply_language_renaming(data)

    # Compute proportions
    proportions_data = compute_proportions(data)
    print(f"Found {len(proportions_data)} lexeme-language combinations")

    # Create plot
    plot_data(proportions_data, str(output_path))


if __name__ == '__main__':
    main()
