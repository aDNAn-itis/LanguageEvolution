#!/usr/bin/env python3
"""
Create animated GIF from AI Historical Linguist HTML report bar charts.

Extracts bar chart data from multiple HTML reports and creates an animated GIF
showing how scores change across different experiments.
"""

import argparse
import glob
import re
from pathlib import Path
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import io


def parse_html_scores(html_file: Path) -> Tuple[str, List[Tuple[str, float]]]:
    """
    Extract language names and scores from HTML report.

    Args:
        html_file: Path to HTML report file

    Returns:
        Tuple of (report_name, list of (language_name, score) tuples)
    """
    with open(html_file, 'r', encoding='utf-8') as f:
        html_content = f.read()

    # Extract report name from filename
    report_name = html_file.stem.replace('_', ' ').title()

    # Find all bar elements with scores
    # Looking for patterns like: <div class="bar-value">3.25</div>
    score_pattern = r'<div class="bar-value">([\d.]+)</div>'
    scores = [float(s) for s in re.findall(score_pattern, html_content)]

    # Find all label elements
    # Looking for patterns like: <div class="label-cell" title="...">Label</div>
    label_pattern = r'<div class="label-cell"[^>]*title="([^"]*)"[^>]*>([^<]*)</div>'
    labels_raw = re.findall(label_pattern, html_content)

    # Use full name from title if available, otherwise use shortened name
    labels = [title if title else short for title, short in labels_raw]

    if len(scores) != len(labels):
        print(f"Warning: Mismatch in {html_file.name}: {len(scores)} scores, {len(labels)} labels")
        # Try to extract labels differently
        if not labels:
            # Fallback: extract just the text content
            label_pattern2 = r'<div class="label-cell"[^>]*>([^<]+)</div>'
            labels = re.findall(label_pattern2, html_content)

    # Labels from HTML are already shortened and formatted by generate_html_report.py
    # No additional shortening needed

    # Combine into list of tuples
    language_scores = list(zip(labels, scores))

    return report_name, language_scores


def create_bar_chart_frame(language_scores: List[Tuple[str, float]],
                           title: str,
                           all_languages: List[str],
                           consistently_high: set = None,
                           consistently_middling: set = None,
                           consistently_low: set = None,
                           always_one: set = None,
                           error_bars: Dict[str, float] = None) -> Image.Image:
    """
    Create a bar chart as a PIL Image.

    Args:
        language_scores: List of (language_name, score) tuples
        title: Title for the chart
        all_languages: All language names across all frames (for consistent ordering)
        consistently_high: Set of languages that are >= 3.0 in all frames
        consistently_middling: Set of languages that are >= 2.0 in all frames
        consistently_low: Set of languages that are >= 1.0 in all frames
        always_one: Set of languages that are always exactly 1.0 in all frames
        error_bars: Dict mapping language names to standard deviation values (optional)

    Returns:
        PIL Image of the bar chart
    """
    if consistently_high is None:
        consistently_high = set()
    if consistently_middling is None:
        consistently_middling = set()
    if consistently_low is None:
        consistently_low = set()
    if always_one is None:
        always_one = set()

    # Create figure with larger size for better plot area
    fig, ax = plt.subplots(figsize=(12, 6))

    # Create dict for quick lookup
    score_dict = dict(language_scores)

    # Get scores in the order of all_languages (use 0 if language not present)
    scores = [score_dict.get(lang, 0) for lang in all_languages]
    languages = all_languages

    # Get error bar values if provided
    yerr = None
    if error_bars is not None:
        yerr = [error_bars.get(lang, 0) for lang in all_languages]

    # Create bar chart with optional error bars
    bars = ax.bar(range(len(languages)), scores, yerr=yerr,
                  error_kw={'elinewidth': 1, 'capsize': 3, 'capthick': 1})

    # Color bars based on consistency thresholds
    for i, (bar, score, lang) in enumerate(zip(bars, scores, languages)):
        if lang in consistently_high:
            bar.set_color('#3498db')  # Blue: Always ≥3.0
        elif lang in consistently_middling:
            bar.set_color('#27ae60')  # Green: Always ≥2.0
        elif lang in consistently_low:
            bar.set_color('#f39c12')  # Orange: Always ≥1.0
        elif lang in always_one:
            bar.set_color('#e74c3c')  # Red: Always 1.0
        else:
            bar.set_color('#95a5a6')  # Gray: Variable/inconsistent

        # Add value labels on top of bars
        if score > 0:
            ax.text(i, score + 0.05, f'{score:.2f}',
                   ha='center', va='bottom', fontweight='bold', fontsize=8)

    # Customize chart with smaller fonts
    ax.set_ylim(0, 4.5)
    ax.set_ylabel('Average Final Score', fontsize=9, fontweight='bold')
    ax.set_title(f'AI Historical Linguist Scores\n{title}',
                fontsize=11, fontweight='bold', pad=15)
    ax.set_xticks(range(len(languages)))
    ax.set_xticklabels(languages, rotation=45, ha='right', fontsize=6)
    ax.tick_params(axis='y', labelsize=8)
    ax.grid(axis='y', alpha=0.3)

    # Add horizontal lines at score boundaries
    ax.axhline(y=3.0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(y=2.0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

    # Add legend with smaller font
    blue_patch = mpatches.Patch(color='#3498db', label='Always ≥3.0')
    green_patch = mpatches.Patch(color='#27ae60', label='Always ≥2.0')
    orange_patch = mpatches.Patch(color='#f39c12', label='Always ≥1.0')
    red_patch = mpatches.Patch(color='#e74c3c', label='Always 1.0')
    ax.legend(handles=[blue_patch, green_patch, orange_patch, red_patch],
             loc='upper right', fontsize=7)

    plt.tight_layout()

    # Convert to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    image = Image.open(buf).copy()
    buf.close()
    plt.close(fig)

    return image


def create_mean_png(html_files: List[Path],
                    output_file: Path):
    """
    Create a PNG showing mean scores across all HTML reports.

    Args:
        html_files: List of HTML report files
        output_file: Output PNG file path
    """
    print(f"Processing {len(html_files)} HTML files for mean scores...")

    # Extract data from all files
    all_data = []
    all_languages_set = set()

    for html_file in html_files:
        report_name, language_scores = parse_html_scores(html_file)
        all_data.append((report_name, language_scores))

        # Collect all language names
        for lang, _ in language_scores:
            all_languages_set.add(lang)

        print(f"  {html_file.name}: {len(language_scores)} languages")

    # Sort languages alphabetically for consistent ordering
    all_languages = sorted(all_languages_set)
    print(f"\nLanguages found: {', '.join(all_languages)}")

    # Calculate mean scores and standard deviations for each language
    language_scores_by_lang = {lang: [] for lang in all_languages}

    for report_name, language_scores in all_data:
        score_dict = dict(language_scores)
        for lang in all_languages:
            if lang in score_dict:
                language_scores_by_lang[lang].append(score_dict[lang])

    # Calculate means and standard deviations
    language_mean_scores = {}
    language_std_devs = {}

    for lang in all_languages:
        scores = language_scores_by_lang[lang]
        if scores:
            import statistics
            language_mean_scores[lang] = statistics.mean(scores)
            # Only calculate std dev if we have more than one score
            if len(scores) > 1:
                language_std_devs[lang] = statistics.stdev(scores)
            else:
                language_std_devs[lang] = 0.0
        else:
            language_mean_scores[lang] = 0.0
            language_std_devs[lang] = 0.0

    # Convert to list of tuples for compatibility
    mean_scores_list = [(lang, language_mean_scores.get(lang, 0.0)) for lang in all_languages]

    print("\nMean scores (± std dev):")
    for lang, mean_score in mean_scores_list:
        std_dev = language_std_devs.get(lang, 0.0)
        print(f"  {lang}: {mean_score:.2f} ± {std_dev:.2f}")

    # Determine consistency levels (languages that meet threshold in ALL frames)
    consistently_high = set(all_languages)
    consistently_middling = set(all_languages)
    consistently_low = set(all_languages)
    always_one = set(all_languages)

    for report_name, language_scores in all_data:
        score_dict = dict(language_scores)
        for lang in list(consistently_high):
            if score_dict.get(lang, 0) < 3.0:
                consistently_high.discard(lang)
        for lang in list(consistently_middling):
            if score_dict.get(lang, 0) < 2.0:
                consistently_middling.discard(lang)
        for lang in list(consistently_low):
            if score_dict.get(lang, 0) < 1.0:
                consistently_low.discard(lang)
        for lang in list(always_one):
            if score_dict.get(lang, 0) != 1.0:
                always_one.discard(lang)

    # Create frame with mean scores and error bars
    print(f"\nGenerating PNG with mean scores and error bars...")
    frame = create_bar_chart_frame(mean_scores_list, "Mean Scores Across All Reports (± SD)",
                                   all_languages, consistently_high, consistently_middling,
                                   consistently_low, always_one, language_std_devs)

    # Save as PNG
    print(f"\nSaving PNG to {output_file}...")
    frame.save(output_file, 'PNG')

    print(f"✓ Created {output_file}")
    print(f"  Size: {output_file.stat().st_size / 1024:.1f} KB")


def create_animated_gif(html_files: List[Path],
                       output_file: Path,
                       duration: int = 1000):
    """
    Create animated GIF from multiple HTML reports.

    Args:
        html_files: List of HTML report files
        output_file: Output GIF file path
        duration: Duration of each frame in milliseconds
    """
    print(f"Processing {len(html_files)} HTML files...")

    # Extract data from all files
    all_data = []
    all_languages_set = set()

    for html_file in html_files:
        report_name, language_scores = parse_html_scores(html_file)
        all_data.append((report_name, language_scores))

        # Collect all language names
        for lang, _ in language_scores:
            all_languages_set.add(lang)

        print(f"  {html_file.name}: {len(language_scores)} languages")

    # Sort languages alphabetically for consistent ordering
    all_languages = sorted(all_languages_set)
    print(f"\nLanguages found: {', '.join(all_languages)}")

    # Determine consistency levels across all frames
    consistently_high = set(all_languages)  # Always >= 3.0
    consistently_middling = set(all_languages)  # Always >= 2.0
    consistently_low = set(all_languages)  # Always >= 1.0
    always_one = set(all_languages)  # Always exactly 1.0

    for report_name, language_scores in all_data:
        score_dict = dict(language_scores)
        for lang in list(consistently_high):
            if score_dict.get(lang, 0) < 3.0:
                consistently_high.discard(lang)
        for lang in list(consistently_middling):
            if score_dict.get(lang, 0) < 2.0:
                consistently_middling.discard(lang)
        for lang in list(consistently_low):
            if score_dict.get(lang, 0) < 1.0:
                consistently_low.discard(lang)
        for lang in list(always_one):
            if score_dict.get(lang, 0) != 1.0:
                always_one.discard(lang)

    if consistently_high:
        print(f"\nLanguages always ≥3.0: {', '.join(sorted(consistently_high))}")
    if consistently_middling:
        print(f"Languages always ≥2.0: {', '.join(sorted(consistently_middling))}")
    if consistently_low:
        print(f"Languages always ≥1.0: {', '.join(sorted(consistently_low))}")
    if always_one:
        print(f"Languages always 1.0: {', '.join(sorted(always_one))}")

    # Create frames
    print("\nGenerating frames...")
    frames = []
    for i, (report_name, language_scores) in enumerate(all_data, 1):
        print(f"  Frame {i}/{len(all_data)}: {report_name}")
        frame = create_bar_chart_frame(language_scores, report_name, all_languages,
                                      consistently_high, consistently_middling, consistently_low, always_one)
        frames.append(frame)

    # Save as animated GIF
    print(f"\nSaving animated GIF to {output_file}...")
    frames[0].save(
        output_file,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,  # Loop forever
        optimize=False
    )

    print(f"✓ Created {output_file}")
    print(f"  Frames: {len(frames)}")
    print(f"  Duration: {duration}ms per frame")
    print(f"  Size: {output_file.stat().st_size / 1024:.1f} KB")


def main():
    parser = argparse.ArgumentParser(
        description='Create animated GIF or mean PNG from AI Historical Linguist HTML report bar charts'
    )
    parser.add_argument(
        'html_files',
        type=str,
        nargs='+',
        help='HTML report files to process'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='comparison.gif',
        help='Output GIF or PNG filename (default: comparison.gif)'
    )
    parser.add_argument(
        '-d', '--duration',
        type=int,
        default=1000,
        help='Duration of each frame in milliseconds (default: 1000)'
    )
    parser.add_argument(
        '--mean',
        action='store_true',
        help='Create PNG with mean scores instead of animated GIF'
    )

    args = parser.parse_args()

    # Expand glob patterns and collect all HTML files
    html_files = []
    for pattern in args.html_files:
        # Expand tilde for home directory
        pattern = Path(pattern).expanduser().as_posix()

        # Try to expand as glob pattern
        matches = glob.glob(pattern)

        if matches:
            # Add all matches
            html_files.extend([Path(m) for m in sorted(matches)])
        else:
            # No glob matches, treat as literal filename
            html_files.append(Path(pattern))

    # Expand output path tilde
    output_file = Path(args.output).expanduser()

    # Validate input files
    if not html_files:
        print("Error: No HTML files specified")
        return 1

    for f in html_files:
        if not f.exists():
            print(f"Error: File not found: {f}")
            return 1

    # Create output based on mode
    if args.mean:
        # Ensure output has .png extension
        if not output_file.suffix.lower() == '.png':
            output_file = output_file.with_suffix('.png')
        create_mean_png(html_files, output_file)
    else:
        # Create animated GIF
        create_animated_gif(html_files, output_file, args.duration)


if __name__ == '__main__':
    main()
