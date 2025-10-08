## Empirical Stem Alternations in Italian

A lightweight, reproducible pipeline for computing stem alternation signatures from Italian verb paradigms. Covers dataset preparation, rule-based stem extraction (IPA and orthography), descriptive statistics, and plotting.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Requirements
- **LeFFI**: clone the corpus and point `--leffi-root` at the directory containing `LeFFI_forms.csv`, `LeFFI_cells.csv`, `LeFFI_lexemes.csv`, `LeFFI_sounds.csv` – <https://github.com/matteo-pellegrini/LeFFI>.
- **UniMorph (it)**: TSV with `lemma\tform\ttags` – <https://github.com/unimorph/ita>.
- **WikiPron**: TSV with `orth\tIPA` for surface forms – <https://github.com/CUNY-CL/wikipron>.

Quick start: run `./fetch_data.sh` to download the minimal files (UniMorph Italian, WikiPron Italian broad IPA, and LeFFI forms) into `data/`. 

## CLI Overview
- `run-pipeline`: end-to-end orchestration (build paradigms → signatures → statistics → plots).
- `compute-signatures`: derive signatures from paradigms. Use `--orthographic` for surface orthography and `--strip-stress` to remove IPA stress marks.
- `run-stats`: summarise signature distributions.
- `plot-signatures`: frequency bar chart and cumulative top-K plot from a signatures table (set `--representation` to label the style).
- `inspect-verb`: inspect a single lemma (forms and computed signature); accepts `--orthographic` and `--strip-stress`.

## Recipes
### LeFFI (IPA, with stress cues)
```bash
run-pipeline \
  --datasets leffi \
  --slotset present6_ind \
  --leffi-root ./data/LeFFI \
  --results-root ./results
```

### LeFFI (IPA, stress stripped)
```bash
run-pipeline \
  --datasets leffi \
  --slotset present6_ind \
  --leffi-root ./data/LeFFI \
  --leffi-strip-stress \
  --results-root ./results
```

### UniMorph + WikiPron (IPA coverage only)
```bash
run-pipeline \
  --datasets unimorph \
  --slotset present6_ind \
  --unimorph-path ./data/unimorph/ita.txt \
  --wikipron-path ./data/wikipron/ita_latn_broad.tsv \
  --results-root ./results
```

### UniMorph Orthography-only (no WikiPron)
```bash
run-pipeline \
  --datasets unimorph \
  --unimorph-path ./data/unimorph/ita.txt \
  --unimorph-orth-only \
  --results-root ./results
```

### Manual workflow
1. **Build paradigms**
   ```bash
   python -m src.pipeline_runner \
     --datasets leffi \
     --moods IND SBJV --tenses PRS --persons 1 2 3 --numbers SG PL \
     --leffi-root ./data/LeFFI \
     --results-root ./results
   ```
   Swap `leffi` for `unimorph` and add `--unimorph-orth-only` if required.
2. **Compute signatures**
   ```bash
   compute-signatures \
     --in ./data/leffi_paradigms.csv \
     --slotset present12 \
     --strip-stress \
     --out ./results/tables/signatures_rulebased_nostress.csv
   ```
   Drop `--strip-stress` (or use `--orthographic`) to change representation.
3. **Summarise statistics**
   ```bash
   run-stats \
     --sigs ./results/tables/signatures_rulebased_nostress.csv \
     --out ./results/tables/summary_rulebased_nostress.json \
     --distribution-out ./results/tables/signature_distribution_rulebased_nostress.csv
   ```
4. **Generate plots**
   ```bash
   plot-signatures \
     --sigs ./results/tables/signatures_rulebased_nostress.csv \
     --outdir ./results/figs/leffi/rulebased_nostress \
     --format png \
     --signature-label-style boxes
   ```
  - If you prefer to control plots via `run-pipeline`, the equivalent flag is `--plot-labels-as-boxes`.

_Stress-stripped LeFFI outputs are written under `rulebased_nostress/`; rows include `stress_stripped=true` for downstream filtering._

### Orthography-only UniMorph run

Skip WikiPron for broad coverage or sanity checks; orthography-only results are suffixed `_orth` and tagged with `representation=orth`.

```bash
run-pipeline \
  --datasets unimorph \
  --unimorph-path ./data/unimorph/ita.txt \
  --unimorph-orth-only \
  --results-root ./results

plot-signatures \
  --sigs ./results/tables/unimorph/signatures_rulebased_orth.csv \
  --stems-column stems_orth \
  --representation orth \
  --outdir ./results/figs/unimorph/rulebased_orth/present6_ind
```

## Feature Bundles (slotsets)
- Built-ins: `present12` (IND+SBJV, 12 slots) and `present6_ind` (IND only).
- Custom bundles: pass all four filters (`--moods`, `--tenses`, `--persons`, `--numbers`). Figure paths include the resulting bundle label (e.g., `IND-PRS-123-SGPL`).

## Outputs
- Tables land in `results/tables/{dataset}/` (signatures, distributions, summaries). Orth-only runs append `_orth`; stress-stripped runs append `_nostress`.
- Figures live in `results/figs/{dataset}/rulebased*/{bundle}/` with bar and cumulative plots. Orthography-only analyses use `rulebased_orth`, stress-stripped IPA uses `rulebased_nostress`.

## Testing

```bash
python -m pytest
```

## Inspect a Lemma

```bash
python -m src.inspect --lemma morire --dataset unimorph \
  --unimorph-path ./data/unimorph/ita.txt \
  --slotset present12 --orthographic

python -m src.inspect --lemma partire --dataset leffi \
  --leffi-root ./data/LeFFI --slotset present12 --strip-stress
```

## Notes
- **Mechanism summary**: paradigms are read in long format (lemma × slot). For each conjugation class we maintain slot-specific suffix tables (`DEFAULT_IPA_EXPONENTS` / `DEFAULT_ORTH_EXPONENTS`). The stem extractor (a) chooses the conjugation via hints, lemma endings, and `-isc-` heuristics, (b) removes the prescribed suffix for each slot, (c) optionally strips stress (`ˈ`) for IPA runs, and (d) records the resulting sequence. Signatures encode unique stem transitions left-to-right (new stem → next integer); statistics and plots consume these signatures. Orthography-only mode reuses the same flow without WikiPron, and stress-stripped runs use the identical tables after removing stress marks.
