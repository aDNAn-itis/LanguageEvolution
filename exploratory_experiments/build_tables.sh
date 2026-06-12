#!/usr/bin/env bash
# Build every result table behind the generated figures, from the raw
# simulation runs (and, when present, collected AIHL outputs).
#
# Run from the repository root, inside the appropriate conda env:
#   conda run -n language_evolution bash exploratory_experiments/build_tables.sh
#
# Inputs are the simulation/AIHL data roots under data/ and the job-batch
# manifests produced by the exploratory_experiments.jobs generators. Outputs
# land in ${TABLES_ROOT} (default: exploratory_experiments/results/tables),
# which is where build_figures.sh reads them from.
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"

RUN_ROOT="${RUN_ROOT:-data/simulations}"
SIM_BATCH="${SIM_BATCH:-exploratory_experiments/generated/jobs/simulations}"
AIHL_BATCH="${AIHL_BATCH:-exploratory_experiments/generated/jobs/aihl}"
TABLES_ROOT="${TABLES_ROOT:-exploratory_experiments/results/tables}"
TICK="${TICK:-2000}"

if [ ! -f "${SIM_BATCH}/manifest.jsonl" ]; then
  echo "ERROR: ${SIM_BATCH}/manifest.jsonl not found."
  echo "Generate the job batch first (no cluster needed when the run data is already present):"
  echo "  python -m exploratory_experiments.jobs.generate_simulations"
  exit 1
fi

mkdir -p "${TABLES_ROOT}"

# --- Simulator metrics ------------------------------------------------------
"${PYTHON_BIN}" -m exploratory_experiments.tables.collect_results \
  --manifest "${SIM_BATCH}/manifest.jsonl" \
  --output "${TABLES_ROOT}/simulator_results.tsv"

# --- Final-system counts at tick ${TICK} ------------------------------------
"${PYTHON_BIN}" -m exploratory_experiments.tables.final_system_counts \
  --run-root "${RUN_ROOT}" \
  --tick "${TICK}" \
  --output-dir "${TABLES_ROOT}/final_system_counts" \
  --population-split-component-run-root "${RUN_ROOT}" \
  --population-split-component-output-dir "${TABLES_ROOT}/population_split_components"

cp "${TABLES_ROOT}/final_system_counts/final_system_counts_compact_by_condition.tsv" \
  "${TABLES_ROOT}/final_system_counts_compact_by_condition.tsv"
cp "${TABLES_ROOT}/population_split_components/population_split_component_counts_by_component.tsv" \
  "${TABLES_ROOT}/population_split_component_counts_by_component.tsv"

# --- Power-law alpha of stem-alternation signature distributions ------------
# Writes the per-run population summary, the per-condition aggregate feeding
# the effect-size heatmap's alpha column, and the per-run alphas for the
# aihl/medoid/popmean representatives (input to the alpha-vs-AIHL figure).
"${PYTHON_BIN}" -m exploratory_experiments.tables.power_law_stem_alternation \
  --runs-glob "${RUN_ROOT}/family=*/condition=*/seed=*" \
  --tick "${TICK}" \
  --output "${TABLES_ROOT}/power_law_per_run.tsv" \
  --aggregated-output "${TABLES_ROOT}/power_law_aggregated.tsv" \
  --representatives-output "${TABLES_ROOT}/power_law_alpha_per_run.tsv"

# --- AIHL score tables -------------------------------------------------------
# Requires the AIHL batch to have been generated and run (LLM API calls);
# skipped when no AIHL manifest is present. For evaluations already present
# under data/aihl, generate the batch with --seeds-from-existing; completed
# runs need no LLM calls.
if [ -f "${AIHL_BATCH}/manifest.jsonl" ]; then
  "${PYTHON_BIN}" -m exploratory_experiments.tables.collect_aihl_results \
    --manifest "${AIHL_BATCH}/manifest.jsonl" \
    --output "${TABLES_ROOT}/aihl_results_per_run.tsv"

  "${PYTHON_BIN}" -m exploratory_experiments.tables.aggregate_aihl_results \
    "${TABLES_ROOT}/aihl_results_per_run.tsv" \
    --output "${TABLES_ROOT}/aihl_aggregated.tsv"

  # Ranked score table with default-equivalent conditions pooled into one
  # baseline row; cascade-targeting and population-split are reported
  # standalone, so they are excluded here.
  "${PYTHON_BIN}" -m exploratory_experiments.tables.generate_aihl_clean_table \
    --input "${TABLES_ROOT}/aihl_results_per_run.tsv" \
    --exclude-family cascade_targeting \
    --exclude-family population_split \
    --omit-n-column \
    --output "${TABLES_ROOT}/aihl_clean_scores_table.tex" \
    --ranked-output "${TABLES_ROOT}/aihl_clean_scores_ranked.tsv"

  # Standalone cascade-targeting aggregate.
  "${PYTHON_BIN}" -m exploratory_experiments.tables.aggregate_aihl_results \
    "${TABLES_ROOT}/aihl_results_per_run.tsv" \
    --include-family cascade_targeting \
    --output "${TABLES_ROOT}/aihl_cascade_targeting_aggregated.tsv"

  # Standalone per-component population-split aggregate.
  if [ -f "${AIHL_BATCH}/components_manifest.jsonl" ]; then
    "${PYTHON_BIN}" -m exploratory_experiments.tables.collect_aihl_results \
      --manifest "${AIHL_BATCH}/components_manifest.jsonl" \
      --output "${TABLES_ROOT}/aihl_population_split_components_per_run.tsv"

    "${PYTHON_BIN}" -m exploratory_experiments.tables.aggregate_aihl_results \
      "${TABLES_ROOT}/aihl_population_split_components_per_run.tsv" \
      --output "${TABLES_ROOT}/aihl_population_split_components_aggregated.tsv"
  fi
else
  echo "NOTE: ${AIHL_BATCH}/manifest.jsonl not found; skipping AIHL tables."
  echo "      Generate and run the AIHL jobs first (see exploratory_experiments/README.md)."
fi

echo "Tables written to ${TABLES_ROOT}"
