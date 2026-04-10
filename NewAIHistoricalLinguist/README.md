# AI Historical Linguist

An agentic system for assessing the plausibility of morphological paradigms using two LLM experts that engage in dialogue.

## Overview

The AI Historical Linguist uses two LLM agents:
- **Assessor**: Analyzes morphological paradigms and evaluates naturalness
- **Critic**: Reviews the assessor's analysis and provides critique

The agents iterate until they reach consensus or a maximum number of rounds is reached.

## Features

- Multi-model support (Claude, GPT, Gemini)
- Iterative dialogue with consensus detection
- Support for multiple dialects
- Reproducible sampling with deterministic seeds
- Structured output in JSONL format
- **Incremental output writing** - Results are saved after each round, so partial results are preserved even if the process fails mid-dialogue

## Installation

Ensure you have the required dependencies:

```bash
pip install anthropic google-generativeai openai jinja2
```

Set up your API keys as environment variables:

```bash
export ANTHROPIC_API_KEY="your-key-here"
export OPENAI_API_KEY="your-key-here"
export GEMINI_API_KEY="your-key-here"
```

## Usage

Basic usage:

```bash
python aihl.py \
  --data data/latin_00.jsonl \
  --output outputs/latin_00_aihl.jsonl
```

With custom models:

```bash
python aihl.py \
  --assessor claude-sonnet-4-20250514 \
  --critic gemini-2.5-flash \
  --data data/latin_00.jsonl \
  --output outputs/latin_00_aihl.jsonl
```

Multiple dialects:

```bash
python aihl.py \
  --data data/dialect1.jsonl data/dialect2.jsonl \
  --output outputs/dialects_aihl.jsonl \
  --max-steps 5
```

For complex morphology (many paradigms):

```bash
python aihl.py \
  --data data/finnish.jsonl \
  --output outputs/finnish_aihl.jsonl \
  --max-paradigms 20 \
  --samples-per-paradigm 3
```

## Arguments

- `--assessor`: Model for assessor linguist (default: gemini-2.5-flash)
- `--critic`: Model for critic linguist (default: gemini-2.5-flash)
- `--data`: Path(s) to JSONL data file(s) (required)
- `--output`: Output JSONL file path (required)
- `--max-steps`: Maximum dialogue iterations (default: 5)
- `--samples-per-paradigm`: Number of samples per paradigm (default: 4)
- `--max-paradigms`: Maximum number of paradigms to include, uses most frequent (default: all)
- `--max-tokens`: Maximum tokens for LLM generation (default: 8192)
- `--temperature`: Temperature for LLM generation (default: 0.7)

## Supported Models

- Claude: `claude-sonnet-4-20250514`, `claude-opus-4-6`, etc.
- GPT: `gpt-5`, `gpt-5-mini`, etc.
- Gemini: `gemini-2.5-flash`, `gemini-2.5-pro`, etc.

## Output Format

The output JSONL file contains one line per dialogue round with:

- `round`: Round number
- `prompt`: Prompt sent to the assessor
- `assessor_response`: Full response from assessor
- `assessor_rating`: Assessor's score (1-4)
- `critique`: Critic's full response
- `critic_rating`: Critic's score (1-4)
- `consensus`: Whether consensus was reached

## Viewing Results

### Terminal Viewer

View results in the terminal:

```bash
# View all rounds
python view_results.py outputs/latin_00_aihl.jsonl

# View specific round
python view_results.py outputs/latin_00_aihl.jsonl -r 2
```

### HTML Report

Generate an interactive HTML report:

```bash
# Single language
python generate_html_report.py outputs/latin_00_aihl.jsonl -o report.html

# Multiple languages
python generate_html_report.py \
  outputs/latin_00_aihl.jsonl \
  outputs/finnish_aihl.jsonl \
  outputs/estonian_aihl.jsonl \
  -o comparison_report.html
```

Features:
- **Summary bar chart** - Visual overview of average final scores across languages
- **Collapsible sections** - Expand/collapse rounds and prompts
- **Color-coded scores** - Visual indicators for plausibility ratings (green=plausible, orange=neutral, red=implausible)
- **Side-by-side comparison** - Multiple languages in one report
- **Interactive** - Click to expand/collapse details
- **Professional formatting** - Clean, readable layout
- **Smart labels** - Automatically shortened language names for readability

Open the HTML file in any web browser to explore the results interactively.

### Animated GIF from Multiple Reports

Create an animated GIF showing how scores change across experiments:

```bash
# Create GIF from multiple HTML reports
python make_gif.py \
  outputs_2/comparison_gemini_claude_2.html \
  outputs_3/comparison_gemini_claude_3.html \
  outputs_4/comparison_gemini_claude_4.html \
  -o scores_over_time.gif

# Adjust frame duration (milliseconds)
python make_gif.py report1.html report2.html report3.html \
  -o comparison.gif \
  --duration 1500
```

The GIF shows:
- Bar charts for each experiment/report
- Consistent language ordering across frames
- Color-coded scores (green/orange/red)
- Frame labels showing which experiment

Perfect for visualizing how scores evolve across different configurations or iterations!

## Scoring

Both agents provide scores on a 1-4 scale:

1. Very implausible as a naturally evolved system
2. Somewhat implausible
3. Somewhat plausible
4. Very plausible as a naturally evolved system

## Data Format

Input JSONL files should have one lexeme per line with fields:

- `lexeme`: Dictionary form
- `paradigm_number`: Paradigm identifier
- `forms`: List of inflected forms
- `affixes`: List of affixes
- `stem_alternant_forms`: List of stem forms
- `stem_alternant_signature`: Pattern of stem alternants

See `data/latin_00.jsonl` for examples.

## Troubleshooting

### Testing API Connectivity

Use the test script to verify your API keys and model access:

```bash
# Test a specific model
python test_models.py claude-sonnet-4-20250514

# Test all common models
python test_models.py
```

### Common Issues

**400 Bad Request Error**
- Check that your model name is correct (use `test_models.py` to verify)
- Ensure prompts aren't exceeding input token limits
- Verify API keys are set correctly

**Model Name Issues**
The system supports common aliases:
- `claude-sonnet-4` → `claude-sonnet-4-20250514`
- `claude-opus-4` → `claude-opus-4-6`
- etc.

**Prompt Too Long**
For languages with very complex morphology (Finnish, Estonian, etc.), prompts can exceed safe limits (70,000+ characters is usually OK, 280,000+ often fails).

The system automatically detects and reduces prompt length by:
1. Estimating prompt length before generation
2. Automatically reducing to most frequent paradigms if too long
3. Logging the adjustments

Manual adjustments:
- Use `--max-paradigms` to limit paradigms (e.g., `--max-paradigms 20`)
- Reduce `--samples-per-paradigm` (e.g., `--samples-per-paradigm 2`)
- The system will show summary statistics about the full dataset even when sampling

**Process Fails Mid-Dialogue**
Results are written incrementally after each round. If the process fails on round 3, you'll still have rounds 1-2 in your output file. Check the output JSONL to see what was completed before the failure.
