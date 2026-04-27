# Empirical Stem Allomorphy

This repository contains the empirical stem allomorphy codebase used
for current cross-language segmentation.
The code supports two segmentation methods:

- Rule-based segmentation for selected Paralex datasets.
- LLM-based segmentation through OpenRouter, Gemini, Anthropic, or OpenAI.

All methods write the same normalized output format, so shared tools can build
signatures, distributions, plots, and comparisons from any method run.


## Quick Start

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Populate raw datasets if `data/raw` is empty:

```bash
./download_raw_data.sh
```

Run the default rule-based Italian pipeline:

```bash
python src/cli.py --method rule-based --language italian
```

This creates a timestamped run directory under:

```text
data/segmented/italian/rule_based/<timestamp>/
```

The most important files are:

- `segmented_forms.csv`: one segmented row per lexeme and paradigm cell.
- `stem_lexemes.csv`: one stem-alternation signature per lexeme.
- `signature_distribution.csv`: aggregate signature counts and probabilities.
- `run_metadata.json`: run settings and source/output paths.

## How Commands Work

Use the unified CLI:

```bash
python src/cli.py --help
```

Commands are selected with `--method`. Use `--` before method-specific options:

```bash
python src/cli.py --method rule-based --language italian -- --max-lexemes 100
```

Top-level `--language` is forwarded where possible. For LLM runs, it is mapped
to the default profile for that language.

## Data Layout

Shared paths are defined in `src/paths.py`:

```text
data/raw/        source Paralex-style datasets
data/staging/    filtered intermediate datasets and LLM logs
data/segmented/  normalized method outputs
figures/         generated plots
```

New method runs use this layout:

```text
data/segmented/<language>/<method>/<timestamp>/
```

Timestamps are UTC tokens like `20260422T153000Z`.


## Segmentation

Segmentation commands produce normalized `segmented_forms.csv` files. Those
files are the shared input to all downstream analysis commands.

### Input Dataset Contract

The loaders expect a Paralex-style data package. Each dataset directory passed
with `--data-dir` must contain:

- exactly one `*package.json` descriptor
- resources named `forms`, `cells`, and `lexemes`
- `forms` columns: `lexeme`, `cell`, `phon_form`
- `cells` column: `cell_id`
- `lexemes` column: `lexeme_id`

The normalized segmented output has these columns:

```text
lexeme, cell, surface_form, stem, suffix
```

### Rule-Based Segmentation

Supported languages:

```text
estonian, finnish, french, hungarian, italian, latin
```

Estonian and Finnish differ from the Romance/Hungarian rule-based cases
because their Paralex packages include `analysed_phon_form` segmentations.
Estonian uses those analyses directly, with extra handling for compound
boundaries. Finnish uses a Finnish suffix table as a heuristic, but lets
`analysed_phon_form` validate and override the split when present.

Run Italian:

```bash
python src/cli.py --method rule-based --language italian
```

Run a small smoke test:

```bash
python src/cli.py --method rule-based --language italian -- \
  --max-lexemes 25 \
  --no-auto-plots
```

Use an explicit dataset directory:

```bash
python src/cli.py --method rule-based --language latin -- \
  --data-dir data/raw/latin
```

Default behavior:

- Builds or reuses a filtered staging dataset when `--data-dir` is not supplied.
- Writes `segmented_forms.csv`.
- Builds `stem_lexemes.csv` and `signature_distribution.csv` unless
  `--no-auto-signatures` is passed.
- Writes plots under `figures/<language>/rule_based/<timestamp>/` unless
  `--no-auto-plots` is passed.

Useful options:

- `--max-lexemes N`: process only the first `N` complete lexemes.
- `--slot-limit N`: keep only the first `N` configured paradigm cells.
- `--output-forms PATH`: write `segmented_forms.csv` to an explicit path.
- `--timestamp TOKEN`: choose the run directory timestamp.

### LLM Segmentation

LLM segmentation is useful for producing the same normalized segmented format
from hosted models. It can incur API costs.

Set an API key for the provider you use:

```bash
export OPENROUTER_API_KEY=...
export GEMINI_API_KEY=...
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
```

Run a small Gemini job:

```bash
python src/cli.py --method llm --language italian -- \
  --provider gemini \
  --model gemini-2.5-flash \
  --limit 10 \
  --max-cost-usd 1
```

Run through OpenRouter:

```bash
python src/cli.py --method llm --language italian -- \
  --provider openrouter \
  --model google/gemini-2.5-flash \
  --limit 10 \
  --max-cost-usd 1
```

Useful options:

- `--profile PROFILE`: select a paradigm profile directly.
- `--cells CELL ...`: process a subset of profile cells.
- `--pos POS`: override the profile's part-of-speech filter.
- `--auto-stage / --no-auto-stage`: build (or skip) a filtered staging dataset
  from `--data-dir`. Auto-staging is on by default so the LLM run sees the same
  POS-filtered, complete-paradigm lexeme set as the rule-based pipeline.
- `--limit N`: process only the first `N` lexemes.
- `--resume`: continue from existing output and log files.
- `--concurrency N`: submit up to `N` lexeme requests in parallel.
- `--max-retries N`: maximum attempts per lexeme (default: 2).
- `--thinking-budget N`: Gemini-only reasoning budget; `0` disables thinking,
  `-1` lets the model choose dynamically, and a positive integer caps it.
- `--max-cost-usd X`: stop before projected cost exceeds `X`.
- `--max-total-tokens N`: stop based on token usage instead of cost.
- `--checkpoint-every N`: write intermediate outputs every `N` processed lexemes.
- `--request-log PATH`, `--usage-summary PATH`, `--progress-file PATH`:
  override the per-run bookkeeping paths.

LLM request logs, usage summaries, and progress files default to the run
directory beside `segmented_forms.csv`.

Both pipelines drop lexemes they cannot fully analyse: the LLM method skips a
lexeme after exhausting retries, and the rule-based method skips a lexeme when
any slot's suffix table fails to match the surface form. This keeps denominators
comparable across methods.

### Paradigm Profiles

A profile declares the language, part of speech, and an ordered 12-cell
feature bundle used to build stem-alternation signatures. All profiles are
registered in `src/paradigms.py` and resolved by both methods through the same
`get_profile`/`resolve_cells` helpers, so the CLIs stay in lock-step.

| Profile ID | Language | POS | Cell bundle |
| --- | --- | --- | --- |
| `italian_verbs_present_indicative_subjunctive` *(default)* | italian | verb | `prs.ind.{1,2,3}.{sg,pl}`, `prs.sbjv.{1,2,3}.{sg,pl}` |
| `french_verbs_present_indicative_subjunctive` | french | verb | `ind.prs.{1,2,3}.{sg,pl}`, `sbjv.prs.{1,2,3}.{sg,pl}` |
| `latin_verbs_present_active_indicative_subjunctive` | latin | verb | `prs.act.ind.{1,2,3}.{sg,pl}`, `prs.act.sbjv.{1,2,3}.{sg,pl}` |
| `estonian_nouns_case12` | estonian | noun | `{nom,gen,part,ill,iness,elat}.{sg,pl}` |
| `finnish_nouns_case12` | finnish | noun | `{nom,gen,part,ill,iness,elat}.{sg,pl}` |
| `hungarian_nouns_case12` | hungarian | noun | `{nom,acc,dat,inst,trans,in_ess}.{sg,pl}` |

To print the authoritative list (with full cell order) from the source:

```bash
PYTHONPATH=src python -c "
from paradigms import PARADIGM_PROFILES
for pid, p in PARADIGM_PROFILES.items():
    print(f'{pid}  [{p.language}/{p.part_of_speech}]')
    for cell in p.default_cells:
        print(f'  - {cell}')
"
```

Select a profile explicitly, or use the top-level `--language` shortcut which
picks the language's default profile:

```bash
python src/cli.py --method llm --language french -- --limit 5
python src/cli.py --method llm -- --profile finnish_nouns_case12 --limit 5
```

Process a subset of a profile's cells with `--cells`; the profile's canonical
cell order is preserved:

```bash
python src/cli.py --method llm --language italian -- \
  --cells prs.ind.1.sg prs.ind.3.sg prs.ind.3.pl \
  --limit 5
```

Rule-based segmentation enforces the profile's full cell bundle by default but
accepts `--slot-limit N` to truncate to the first `N` cells of the bundle.

### Extending Profiles and Languages

Profiles, supported languages, and rule tables are kept in a small number of
files so the scope of any extension is explicit.

| What you want to add | Where it lives | What to register |
| --- | --- | --- |
| A new feature bundle for an existing language (e.g. Italian imperfect) | `src/paradigms.py` | new cell tuple, new `ParadigmProfile` in `PARADIGM_PROFILES` |
| A new language for LLM segmentation only | `src/paradigms.py` | new `ParadigmProfile` (the LLM CLI is language-agnostic) |
| A new language for rule-based segmentation | `src/paradigms.py` + `src/method/rule_based/rules/<lang>.py` + `src/method/rule_based/languages.py` | profile, suffix table and class resolver, `LanguageConfig` entry |

#### Add a new feature bundle for an existing language

1. In `src/paradigms.py`, define an ordered cell tuple listing the new bundle
   (the signature builder walks cells in this order; duplicates are rejected).
2. Register a new `ParadigmProfile` entry in `PARADIGM_PROFILES`. Give it a
   descriptive `profile_id`, reuse the existing `language` token, and set both
   `supported_cells` and `default_cells` to your tuple (they may differ if you
   want the profile to accept a superset but default to a subset).
3. For LLM runs, select it with `--profile <new_id>` or add a second language
   token if you want `--language` to pick it. The top-level
   `default_profile_for_language` helper expects exactly one profile per
   language, so multi-profile languages must be targeted with `--profile`
   explicitly.
4. For rule-based runs, add the bundle's cells to the corresponding rule table
   in `src/method/rule_based/rules/<lang>.py` (see below) and register a
   `LanguageConfig` variant, or update the existing one's `fixed_slots` when
   the new bundle supersedes the old default.

#### Add a new language

1. Drop a Paralex-style dataset under `data/raw/<language>/` (or extend
   `download_raw_data.sh`). It must provide `forms`, `cells`, and `lexemes`
   resources with the usual columns (see "Input Dataset Contract" above).
2. Add a `ParadigmProfile` in `src/paradigms.py` declaring the language, POS,
   and ordered cells. Whitespace- and case-normalize the language token; the
   CLI uses lowercase tokens like `italian`, `french`.
3. For LLM segmentation you are done: run
   `python src/cli.py --method llm --language <new> -- ...`. Auto-staging
   will filter the raw data to the new profile's cells and POS.
4. For rule-based segmentation, add:
   - `src/method/rule_based/rules/<new>.py` exporting a `SUFFIXES`
     `SuffixTable` keyed by inflection class, and a
     `resolve_class(lexeme_id, lexeme_row, lexeme_forms)` function. Mirror the
     structure in `italian.py` or `latin.py`.
   - an entry in `src/method/rule_based/languages.py`:

     ```python
     new_config = LanguageConfig(
         name="new",
         data_dir=RAW_DATA_ROOT / "new",
         stem_model=SuffixStemModel(new_rules.SUFFIXES, new_rules.resolve_class),
         default_pos=_default_pos("new"),
         fixed_slots=_default_slots("new"),
     )
     ```

     Add the config to the `LANGUAGES` dict. Set `lexeme_pos_field` or
     `forms_pos_field` if the dataset needs a POS filter at load time.
5. For languages whose Paralex package already carries pre-segmented analyses,
   you may be able to use `SegmentedStemModel("analysed_phon_form")` directly,
   as Estonian does. Finnish is a hybrid example: it keeps a language-specific
   rule file and suffix table, but validates and overrides splits with
   `analysed_phon_form` when available.

### Build Staging Datasets

Create a filtered Paralex-compatible dataset under `data/staging`:

```bash
python src/cli.py --method staging -- \
  --input-dir data/raw/italian \
  --name selected_italian_verbs \
  --profile italian_verbs_present_indicative_subjunctive
```

Then run a method against the staged data:

```bash
python src/cli.py --method rule-based --language italian -- \
  --data-dir data/staging/italian/selected_italian_verbs
```

## Analysis

Analysis commands consume normalized segmentation outputs and derive
stem-alternation signatures, aggregate distributions, comparisons, and
rank-frequency shape summaries.

The examples below assume that you have already generated method runs. Replace
`<timestamp>`, `<rule_timestamp>`, and `<llm_timestamp>` with the run directory
tokens created by the segmentation commands.

### Build Signatures From Existing Segmentation

If you already have a normalized `segmented_forms.csv`, build per-lexeme
signatures with:

```bash
python src/cli.py --method signatures -- \
  --input-forms data/segmented/italian/rule_based/<timestamp>/segmented_forms.csv
```

For datasets without a registered profile, omit `--profile` and the cell order
will be inferred from the input.

### Analyze Signatures

Build a signature distribution and optional plots from `stem_lexemes.csv`:

```bash
python src/cli.py --method signature-analysis -- \
  --input data/segmented/italian/rule_based/<timestamp>/stem_lexemes.csv
```

Write a JSON summary:

```bash
python src/cli.py --method signature-analysis -- \
  --input data/segmented/italian/rule_based/<timestamp>/stem_lexemes.csv \
  --summary-output data/segmented/italian/rule_based/<timestamp>/summary.json
```

### Compare Runs

Compare two run directories or two `stem_lexemes.csv` files:

```bash
python src/cli.py --method signature-comparison -- \
  --pair italian \
    data/segmented/italian/rule_based/<rule_timestamp> \
    data/segmented/italian/llm/<llm_timestamp> \
  --align-by-profile
```

Add `--details-dir PATH` to write per-lexeme comparisons and signature-pair
tables.

Sample lexemes for one or more signatures:

```bash
python src/cli.py --method signature-examples -- \
  --input data/segmented/italian/rule_based/<timestamp> \
  --rank 1 \
  --n 10
```

Compare normalized `segmented_forms.csv` outputs directly:

```bash
python src/cli.py --method segmentation-comparison -- \
  --left data/segmented/italian/rule_based/<rule_timestamp> \
  --right data/segmented/italian/llm/<llm_timestamp> \
  --output-csv data/analysis/italian_segmentation_differences.csv \
  --sample-by-signature left
```

Build the standard review example bundle:

```bash
python src/cli.py --method segmentation-examples
```

### Fit Power Law Distribution Shapes

Fit power law summaries to one or more signature distributions:

```bash
python src/cli.py --method distribution-shape -- \
  --run italian rule_based data/segmented/italian/rule_based/<timestamp>
```

This writes:

- `power_law_shape_fits.csv`
- `power_law_shape_fits.md`
- `power_law_shape_fits.tex`
- `summary.json`
- an optional grouped figure under `figures/`
