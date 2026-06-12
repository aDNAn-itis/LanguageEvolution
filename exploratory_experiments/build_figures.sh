#!/usr/bin/env bash
# Build every generated result figure and LaTeX table.
#
# Run from the repository root, inside the appropriate conda env:
#   conda run -n language_evolution bash exploratory_experiments/build_figures.sh
#
# Reads the result tables written by build_tables.sh (so it needs no raw run
# data and no LLM access) and writes the figures, with the LaTeX tables
# alongside their source TSVs in TABLES_ROOT. Set TABLES_ROOT= and
# OUTPUT_ROOT= to read from or write to a different location.
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"
TABLES_ROOT="${TABLES_ROOT:-exploratory_experiments/results/tables}"
OUTPUT_ROOT="${OUTPUT_ROOT:-exploratory_experiments/results/figures}"

# --- Final-system count figures ---------------------------------------------
"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_final_system_counts \
  --input "${TABLES_ROOT}/final_system_counts_compact_by_condition.tsv" \
  --output-prefix "${OUTPUT_ROOT}/counts_all_conditions_clean_grouped" \
  --selection all \
  --label-style clean \
  --no-main-title \
  --exclude-family cascade_targeting \
  --exclude-family population_split

"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_final_system_counts \
  --input "${TABLES_ROOT}/final_system_counts_compact_by_condition.tsv" \
  --output-prefix "${OUTPUT_ROOT}/cascade_targeting_counts" \
  --selection all \
  --label-style clean \
  --no-main-title \
  --include-family cascade_targeting \
  --exclude-condition cascade_targeting/component_0

"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_population_split_component_counts \
  --input "${TABLES_ROOT}/population_split_component_counts_by_component.tsv" \
  --output-prefix "${OUTPUT_ROOT}/population_split_component_counts" \
  --table-output "${OUTPUT_ROOT}/population_split_component_counts_table.tex"

# --- Simulator-metric effect-size heatmap ------------------------------------
"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_results \
  --results-tsv "${TABLES_ROOT}/simulator_results.tsv" \
  --output-dir "${OUTPUT_ROOT}/heatmaps" \
  --exclude-family affix_inventory \
  --exclude-family cascade_targeting \
  --exclude-family population_split \
  --power-law-aggregated-tsv "${TABLES_ROOT}/power_law_aggregated.tsv"

# --- AIHL score figures -------------------------------------------------------
"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_aihl_scores \
  --input "${TABLES_ROOT}/aihl_clean_scores_ranked.tsv" \
  --output-dir "${OUTPUT_ROOT}/aihl" \
  --plot aggregated

"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_aihl_scores \
  --input "${TABLES_ROOT}/aihl_clean_scores_ranked.tsv" \
  --output-dir "${OUTPUT_ROOT}/aihl" \
  --sort-by score \
  --plot aggregated \
  --aggregated-name overall_aihl_scores_ordered

"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_aihl_scores \
  --input "${TABLES_ROOT}/aihl_cascade_targeting_aggregated.tsv" \
  --output-dir "${OUTPUT_ROOT}/aihl" \
  --plot aggregated \
  --aggregated-name cascade_targeting_aihl_scores \
  --exclude-condition cascade_targeting/component_0

"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_aihl_scores \
  --input "${TABLES_ROOT}/aihl_population_split_components_aggregated.tsv" \
  --population-split-components \
  --output-prefix "${OUTPUT_ROOT}/aihl/population_split_component_aihl_scores" \
  --table-output "${OUTPUT_ROOT}/aihl/population_split_component_aihl_table.tex"

# --- Alpha-vs-AIHL scatter ----------------------------------------------------
"${PYTHON_BIN}" -m exploratory_experiments.figures.plot_power_law_alpha_aihl \
  --alpha-per-run "${TABLES_ROOT}/power_law_alpha_per_run.tsv" \
  --aihl-per-run "${TABLES_ROOT}/aihl_results_per_run.tsv" \
  --output-dir "${OUTPUT_ROOT}/power_law_alpha_aihl" \
  --exclude-family cascade_targeting \
  --exclude-family population_split

# --- LaTeX tables --------------------------------------------------------------
"${PYTHON_BIN}" -m exploratory_experiments.tables.generate_aihl_clean_table \
  --input "${TABLES_ROOT}/aihl_results_per_run.tsv" \
  --exclude-family cascade_targeting \
  --exclude-family population_split \
  --omit-n-column \
  --output "${TABLES_ROOT}/aihl_clean_scores_table.tex" \
  --ranked-output "${TABLES_ROOT}/aihl_clean_scores_ranked.tsv"

"${PYTHON_BIN}" -m exploratory_experiments.tables.generate_aihl_family_table \
  --input "${TABLES_ROOT}/aihl_results_per_run.tsv" \
  --exclude-family cascade_targeting \
  --exclude-family population_split \
  --output "${TABLES_ROOT}/aihl_family_scores_table.tex"

"${PYTHON_BIN}" -m exploratory_experiments.tables.generate_aihl_standalone_tables \
  --cascade-aggregate "${TABLES_ROOT}/aihl_cascade_targeting_aggregated.tsv" \
  --components-aggregate "${TABLES_ROOT}/aihl_population_split_components_aggregated.tsv" \
  --output-dir "${TABLES_ROOT}"

echo "Figures written to ${OUTPUT_ROOT}; LaTeX tables written to ${TABLES_ROOT}"
