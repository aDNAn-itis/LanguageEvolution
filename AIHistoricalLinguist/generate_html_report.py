#!/usr/bin/env python3
"""
Generate HTML report from AI Historical Linguist JSONL outputs.
Creates an interactive report with collapsible sections for each dialogue round.
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Historical Linguist Report</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f5f5f5;
            padding: 20px;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }

        h1 {
            color: #2c3e50;
            margin-bottom: 10px;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }

        .generated-date {
            color: #7f8c8d;
            font-size: 0.9em;
            margin-bottom: 30px;
        }

        .language-panel {
            margin-bottom: 40px;
            border: 1px solid #ddd;
            border-radius: 6px;
            overflow: hidden;
        }

        .language-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            cursor: pointer;
            user-select: none;
        }

        .language-header:hover {
            opacity: 0.95;
        }

        .language-name {
            font-size: 1.5em;
            font-weight: bold;
            margin-bottom: 5px;
        }

        .language-summary {
            font-size: 0.95em;
            opacity: 0.9;
        }

        .consensus-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 0.85em;
            font-weight: bold;
            margin-left: 10px;
        }

        .consensus-yes {
            background-color: #27ae60;
            color: white;
        }

        .consensus-no {
            background-color: #e74c3c;
            color: white;
        }

        .language-content {
            padding: 20px;
            background-color: #fafafa;
        }

        .round {
            margin-bottom: 20px;
            border: 1px solid #e0e0e0;
            border-radius: 6px;
            background-color: white;
            overflow: hidden;
        }

        .round-header {
            background-color: #ecf0f1;
            padding: 15px;
            cursor: pointer;
            user-select: none;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .round-header:hover {
            background-color: #e0e6e8;
        }

        .round-title {
            font-weight: bold;
            font-size: 1.1em;
            color: #2c3e50;
        }

        .round-scores {
            display: flex;
            gap: 15px;
        }

        .score {
            padding: 5px 15px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 0.9em;
        }

        .score-assessor {
            background-color: #3498db;
            color: white;
        }

        .score-critic {
            background-color: #9b59b6;
            color: white;
        }

        .round-content {
            padding: 20px;
            display: none;
        }

        .round-content.show {
            display: block;
        }

        .response-section {
            margin-bottom: 25px;
        }

        .response-header {
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 10px;
            padding: 8px 12px;
            border-left: 4px solid #3498db;
            background-color: #ecf0f1;
        }

        .response-header.critic {
            border-left-color: #9b59b6;
        }

        .response-content {
            padding: 15px;
            background-color: #f9f9f9;
            border-radius: 4px;
            white-space: pre-wrap;
            font-family: 'Georgia', serif;
            line-height: 1.8;
        }

        .toggle-arrow {
            transition: transform 0.3s;
            display: inline-block;
            margin-right: 8px;
        }

        .toggle-arrow.open {
            transform: rotate(90deg);
        }

        .collapse-all-btn {
            background-color: #95a5a6;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            cursor: pointer;
            font-size: 0.9em;
            margin-bottom: 15px;
        }

        .collapse-all-btn:hover {
            background-color: #7f8c8d;
        }

        .prompt-section {
            margin-bottom: 20px;
            padding: 10px;
            background-color: #fff9e6;
            border-left: 4px solid #f39c12;
            border-radius: 4px;
        }

        .prompt-header {
            font-weight: bold;
            color: #e67e22;
            margin-bottom: 8px;
            cursor: pointer;
            user-select: none;
        }

        .prompt-content {
            display: none;
            padding: 10px;
            background-color: #fffbf0;
            border-radius: 4px;
            white-space: pre-wrap;
            font-size: 0.85em;
            max-height: 300px;
            overflow-y: auto;
        }

        .prompt-content.show {
            display: block;
        }

        .summary-chart {
            margin: 30px 0;
            padding: 20px;
            background-color: #f8f9fa;
            border-radius: 8px;
            border: 1px solid #dee2e6;
        }

        .chart-title {
            font-size: 1.2em;
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 20px;
            text-align: center;
        }

        .chart-container {
            display: flex;
            align-items: flex-end;
            justify-content: space-around;
            height: 250px;
            padding: 10px;
            padding-bottom: 0;
            border-bottom: 2px solid #333;
            gap: 10px;
            position: relative;
        }

        .bar-wrapper {
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            max-width: 120px;
            position: relative;
        }

        .bar-column {
            width: 100%;
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        .bar {
            width: 100%;
            background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
            border-radius: 4px 4px 0 0;
            transition: opacity 0.3s;
            position: relative;
            min-height: 5px;
        }

        .bar:hover {
            opacity: 0.8;
        }

        .bar-value {
            position: absolute;
            top: -25px;
            width: 100%;
            text-align: center;
            font-weight: bold;
            font-size: 0.9em;
            color: #2c3e50;
        }

        .bar-label {
            position: absolute;
            bottom: -30px;
            font-size: 0.85em;
            color: #555;
            text-align: center;
            word-wrap: break-word;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 100%;
        }

        .labels-row {
            display: flex;
            justify-content: space-around;
            gap: 10px;
            margin-top: 10px;
            padding: 0 10px;
        }

        .label-cell {
            flex: 1;
            max-width: 120px;
            font-size: 0.7em;
            color: #555;
            text-align: center;
            word-wrap: break-word;
        }

        .chart-y-axis {
            position: relative;
            height: 250px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-right: 10px;
            padding-right: 10px;
            border-right: 2px solid #333;
            padding-bottom: 0;
        }

        .y-axis-label {
            font-size: 0.75em;
            color: #666;
            text-align: right;
            line-height: 1;
        }

        .chart-wrapper {
            display: flex;
            align-items: stretch;
        }

        .chart-and-labels {
            flex: 1;
            display: flex;
            flex-direction: column;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 AI Historical Linguist Report</h1>
        <p class="generated-date">Generated: {{ generated_date }}</p>

        {{ content }}
    </div>

    <script>
        // Toggle language panel
        document.querySelectorAll('.language-header').forEach(header => {
            header.addEventListener('click', function() {
                const content = this.nextElementSibling;
                content.style.display = content.style.display === 'none' ? 'block' : 'none';
            });
        });

        // Toggle round content
        document.querySelectorAll('.round-header').forEach(header => {
            header.addEventListener('click', function() {
                const content = this.nextElementSibling;
                const arrow = this.querySelector('.toggle-arrow');
                content.classList.toggle('show');
                arrow.classList.toggle('open');
            });
        });

        // Toggle prompt content
        document.querySelectorAll('.prompt-header').forEach(header => {
            header.addEventListener('click', function() {
                const content = this.nextElementSibling;
                content.classList.toggle('show');
            });
        });

        // Collapse/Expand all rounds
        document.querySelectorAll('.collapse-all-btn').forEach(btn => {
            btn.addEventListener('click', function() {
                const panel = this.closest('.language-content');
                const rounds = panel.querySelectorAll('.round-content');
                const arrows = panel.querySelectorAll('.toggle-arrow');

                const anyOpen = Array.from(rounds).some(r => r.classList.contains('show'));

                if (anyOpen) {
                    // If any are open, collapse all
                    rounds.forEach(r => r.classList.remove('show'));
                    arrows.forEach(a => a.classList.remove('open'));
                    this.textContent = 'Expand All Rounds';
                } else {
                    // If none are open, expand all
                    rounds.forEach(r => r.classList.add('show'));
                    arrows.forEach(a => a.classList.add('open'));
                    this.textContent = 'Collapse All Rounds';
                }
            });
        });
    </script>
</body>
</html>
"""


def load_jsonl_results(filepath: Path) -> List[Dict[str, Any]]:
    """Load results from JSONL file."""
    results = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            results.append(json.loads(line.strip()))
    return results


def format_score_color(score: int) -> str:
    """Get color class based on score."""
    if score >= 3:
        return "background-color: #27ae60;"  # Green
    elif score >= 2:
        return "background-color: #f39c12;"  # Orange
    else:
        return "background-color: #e74c3c;"  # Red


def generate_round_html(round_data: Dict[str, Any], round_num: int) -> str:
    """Generate HTML for a single round."""
    assessor_score = round_data.get('assessor_rating', 0)
    critic_score = round_data.get('critic_rating', 0)
    consensus = round_data.get('consensus', False)

    html = f"""
    <div class="round">
        <div class="round-header">
            <div class="round-title">
                <span class="toggle-arrow">▶</span>
                Round {round_num}
                {f'<span class="consensus-badge consensus-yes">CONSENSUS</span>' if consensus else ''}
            </div>
            <div class="round-scores">
                <span class="score score-assessor" style="{format_score_color(assessor_score)}">
                    Assessor: {assessor_score}/4
                </span>
                <span class="score score-critic" style="{format_score_color(critic_score)}">
                    Critic: {critic_score}/4
                </span>
            </div>
        </div>
        <div class="round-content">
    """

    # Prompt (collapsible)
    if 'prompt' in round_data:
        prompt_preview = round_data['prompt'][:200] + "..." if len(round_data['prompt']) > 200 else round_data['prompt']
        html += f"""
            <div class="prompt-section">
                <div class="prompt-header">📋 Prompt (click to expand)</div>
                <div class="prompt-content">{escape_html(round_data['prompt'])}</div>
            </div>
        """

    # Assessor response
    html += f"""
        <div class="response-section">
            <div class="response-header">
                🎓 Assessor Response (Score: {assessor_score}/4)
            </div>
            <div class="response-content">{escape_html(round_data.get('assessor_response', 'N/A'))}</div>
        </div>
    """

    # Critic response
    html += f"""
        <div class="response-section">
            <div class="response-header critic">
                🔍 Critic Response (Score: {critic_score}/4)
            </div>
            <div class="response-content">{escape_html(round_data.get('critique', 'N/A'))}</div>
        </div>
        </div>
    </div>
    """

    return html


def escape_html(text: str) -> str:
    """Escape HTML special characters."""
    return (text
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('"', '&quot;')
            .replace("'", '&#39;'))


def shorten_language_name(full_name: str) -> str:
    """
    Shorten language name intelligently.

    For synthetic languages (starting with "synth"), keep the identifying number
    (e.g., "synth_bot_49" from "synth_bot_49__adoption_method__degree__seed_1003_00_00").

    For other languages, take prefix up to first number.

    Args:
        full_name: Full language name from filename

    Returns:
        Shortened name
    """
    import re

    # Special handling for synthetic languages
    if full_name.lower().startswith('synth'):
        # Remove model information (e.g., _aihl_claude-sonnet-4-20250514_gemini-2.5-pro)
        short_name = re.sub(r'_aihl.*$', '', full_name)
        # Remove trailing _NN_NN patterns (e.g., _00_00)
        short_name = re.sub(r'(_\d+_\d+)+$', '', short_name)
        return short_name

    # For other languages, find first digit in the name
    match = re.search(r'\d', full_name)
    if match:
        # Take everything before the first digit
        short_name = full_name[:match.start()].strip()
        # Remove trailing underscores or hyphens
        short_name = short_name.rstrip('_- ')
        return short_name if short_name else full_name
    return full_name


def generate_summary_chart(language_scores: List[tuple]) -> str:
    """
    Generate HTML for summary bar chart.

    Args:
        language_scores: List of (language_name, avg_score) tuples

    Returns:
        HTML string for the chart
    """
    if not language_scores:
        return ""

    max_score = 4.0  # Scores are 1-4
    chart_height = 250

    html = """
    <div class="summary-chart">
        <div class="chart-title">📊 Summary: Average Final Scores by Language</div>
        <div class="chart-wrapper">
            <div class="chart-y-axis">
                <div class="y-axis-label">4.0</div>
                <div class="y-axis-label">3.0</div>
                <div class="y-axis-label">2.0</div>
                <div class="y-axis-label">1.0</div>
                <div class="y-axis-label">0.0</div>
            </div>
            <div class="chart-and-labels">
                <div class="chart-container">
    """

    # Generate bars
    for lang_name, avg_score in language_scores:
        # Calculate bar height
        bar_height_px = (avg_score / max_score) * (chart_height - 20)

        # Color based on score
        if avg_score >= 3.0:
            color = 'linear-gradient(180deg, #27ae60 0%, #229954 100%)'
        elif avg_score >= 2.0:
            color = 'linear-gradient(180deg, #f39c12 0%, #e67e22 100%)'
        else:
            color = 'linear-gradient(180deg, #e74c3c 0%, #c0392b 100%)'

        html += f"""
                <div class="bar-wrapper">
                    <div class="bar" style="height: {bar_height_px}px; background: {color};">
                        <div class="bar-value">{avg_score:.2f}</div>
                    </div>
                </div>
        """

    html += """
                </div>
                <div class="labels-row">
    """

    # Generate labels below the chart
    for lang_name, avg_score in language_scores:
        # Format the shortened name for display (underscores to spaces, title case)
        display_name = lang_name.replace('_', ' ').title()
        html += f"""
                    <div class="label-cell" title="{escape_html(display_name)}">{escape_html(display_name)}</div>
        """

    html += """
                </div>
            </div>
        </div>
    </div>
    """

    return html


def generate_language_panel(language_name: str, rounds: List[Dict[str, Any]]) -> str:
    """Generate HTML for a language panel."""
    final_round = rounds[-1]
    consensus = final_round.get('consensus', False)
    final_assessor = final_round.get('assessor_rating', 0)
    final_critic = final_round.get('critic_rating', 0)

    consensus_badge = f'<span class="consensus-badge consensus-{"yes" if consensus else "no"}">' \
                     f'{"CONSENSUS" if consensus else "NO CONSENSUS"}</span>'

    html = f"""
    <div class="language-panel">
        <div class="language-header">
            <div class="language-name">{language_name}</div>
            <div class="language-summary">
                {len(rounds)} round{"s" if len(rounds) != 1 else ""} |
                Final Scores: Assessor {final_assessor}/4, Critic {final_critic}/4
                {consensus_badge}
            </div>
        </div>
        <div class="language-content" style="display: block;">
            <button class="collapse-all-btn">Expand All Rounds</button>
    """

    # Add all rounds
    for i, round_data in enumerate(rounds, 1):
        html += generate_round_html(round_data, i)

    html += """
        </div>
    </div>
    """

    return html


def generate_html_report(results_files: List[Path], output_file: Path):
    """
    Generate HTML report from JSONL result files.

    Args:
        results_files: List of paths to JSONL result files
        output_file: Path to write HTML report
    """
    content = ""
    language_scores = []

    for results_file in results_files:
        # Shorten the raw filename first, then format for display
        raw_name = results_file.stem
        shortened = shorten_language_name(raw_name)
        # Convert to display format (underscores to spaces, title case)
        language_name = shortened.replace('_', ' ').title()

        # Load rounds
        rounds = load_jsonl_results(results_file)

        if not rounds:
            print(f"Warning: No rounds found in {results_file}")
            continue

        # Calculate average final score
        final_round = rounds[-1]
        final_assessor = final_round.get('assessor_rating', 0)
        final_critic = final_round.get('critic_rating', 0)
        avg_score = (final_assessor + final_critic) / 2.0
        # Store the shortened (unformatted) name for later use in charts
        language_scores.append((shortened, avg_score))

        # Generate panel with formatted name
        content += generate_language_panel(language_name, rounds)

    # Generate summary chart if we have any languages
    summary_chart = ""
    if language_scores:
        summary_chart = generate_summary_chart(language_scores)

    # Combine chart and content
    full_content = summary_chart + content

    # Generate final HTML
    html = HTML_TEMPLATE.replace('{{ content }}', full_content)
    html = html.replace('{{ generated_date }}', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"HTML report generated: {output_file}")
    print(f"Included {len(results_files)} language(s)")


def main():
    parser = argparse.ArgumentParser(
        description='Generate HTML report from AI Historical Linguist results'
    )
    parser.add_argument(
        'results_files',
        type=str,
        nargs='+',
        help='Path(s) to JSONL result file(s)'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='aihl_report.html',
        help='Output HTML file path (default: aihl_report.html)'
    )

    args = parser.parse_args()

    # Convert to Path objects
    results_files = [Path(f) for f in args.results_files]
    output_file = Path(args.output)

    # Validate input files
    for f in results_files:
        if not f.exists():
            print(f"Error: File not found: {f}")
            return 1

    # Generate report
    generate_html_report(results_files, output_file)
    print(f"\nOpen the report in your browser:")
    print(f"  file://{output_file.absolute()}")


if __name__ == '__main__':
    main()
