"""Generate a ranked LaTeX table of AIHL plausibility scores.

Reads the aggregated results TSV produced by aggregate_aihl_results.py and
writes a standalone LaTeX table, ranked from most to least plausible.

Example:
  python -m exploratory_experiments.tables.generate_aihl_table \\
    --input exploratory_experiments/generated/tables/aihl_aggregated.tsv \\
    --output exploratory_experiments/generated/tables/aihl_scores_table.tex
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from exploratory_experiments.tables.baseline_metadata import (
    baseline_condition,
    is_baseline_condition,
)


FAMILY_LABELS: Dict[str, str] = {
    "adoption_method":       "Adoption method",
    "bernoulli_novelty":     "Bernoulli novelty",
    "bernoulli_probability": "Bernoulli probability",
    "birth_death":           "Birth/death",
    "cascade_targeting":     "Cascade targeting",
    "compression":           "Compression",
    "compression_threshold": "Compression threshold",
    "dialect_variation":     "Dialect variation",
    "affix_inventory":       "Affix inventory",
    "form_targeting":        "Form targeting",
    "population_size":       "Population size",
    "population_split":      "Population split",
    "scheduler":             "Scheduler",
    "topology":              "Topology",
    "utterance_length":      "Utterance length",
}

CONDITION_LABELS: Dict[str, str] = {
    "bernoulli":                        "Bernoulli",
    "cumulative":                       "Cumulative",
    "degree":                           "Degree",
    "novelty_0":                        "$\\nu = 0.0$",
    "novelty_0_25":                     "$\\nu = 0.25$",
    "novelty_0_5":                      "$\\nu = 0.5$",
    "novelty_0_75":                     "$\\nu = 0.75$",
    "p_0_001":                          "$p = 0.001$",
    "p_0_01":                           "$p = 0.01$",
    "p_0_05":                           "$p = 0.05$",
    "p_0_2":                            "$p = 0.2$",
    "p_0_5":                            "$p = 0.5$",
    "none":                             "None",
    "nonpersistent_gen_100":            "Nonpersistent ($g = 100$)",
    "persistent_gen_100":               "Persistent ($g = 100$)",
    "persistent_gen_25":                "Persistent ($g = 25$)",
    "all":                              "All",
    "component_0":                      "Targeted subset",
    "degree_high_frac_0_25":            "Degree-high (frac.\\ 0.25)",
    "degree_low_frac_0_25":             "Degree-low (frac.\\ 0.25)",
    "random_frac_0_25":                 "Random (frac.\\ 0.25)",
    "drastic_thresh_0_6":               "Class consensus ($\\theta = 0.6$)",
    "snap_to_shape_r_0_2_thresh_0_7":   "Global drift ($r = 0.2$, $\\theta = 0.7$)",
    "drastic_thresh_0_4":               "Class consensus ($\\theta = 0.4$)",
    "drastic_thresh_0_5":               "Class consensus ($\\theta = 0.5$)",
    "drastic_thresh_0_7":               "Class consensus ($\\theta = 0.7$)",
    "different_stems_50":                "50 differing stems",
    "different_stems_25":                "25 differing stems",
    "different_stems_10":                "10 differing stems",
    "different_stems_5":                 "5 differing stems",
    "latin_6":                           "Latin-based affixes",
    "random_6":                          "Alternate 6 affixes",
    "affix_target":                     "Affix target",
    "cell_only":                        "Cell only",
    "stem_target":                      "Stem target",
    "n_10":                             "$n = 10$",
    "n_20":                             "$n = 20$",
    "n_40":                             "$n = 40$",
    "n_80":                             "$n = 80$",
    "components_1":                     "1 component",
    "components_2":                     "2 components",
    "components_3":                     "3 components",
    "async":                            "Asynchronous",
    "randomized_async":                 "Randomized async",
    "randomized_sync":                  "Randomized sync",
    "sync":                             "Synchronous",
    "complete":                         "Complete",
    "erdos_renyi_p_0_210526":           "Erd\\H{o}s--R\\'enyi ($p \\approx 0.21$)",
    "log_normal_mu_1_2_sigma_0_35":     "Log-normal ($\\mu = 1.2$, $\\sigma = 0.35$)",
    "scale_free_m_2":                   "Scale-free ($m = 2$)",
    "u_10":                             "$u = 10$",
    "u_50":                             "$u = 50$",
    "u_100":                            "$u = 100$",
    "u_200":                            "$u = 200$",
}

# Mean score thresholds for the three banded horizontal rules
BAND_THRESHOLDS = (3.0, 2.5)


def _load(path: Path) -> List[dict]:
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            row["mean_score"] = float(row["mean_score"])
            row["std_score"] = float(row["std_score"])
            rows.append(row)
    return rows


def _table_body(rows: List[dict]) -> str:
    lines: List[str] = []
    prev_band = None
    for i, r in enumerate(rows, 1):
        mean = r["mean_score"]
        band = sum(1 for t in BAND_THRESHOLDS if mean < t)
        if prev_band is not None and band != prev_band:
            lines.append("\\hline")
        prev_band = band

        fam  = FAMILY_LABELS.get(r["family"], r["family"])
        cond = CONDITION_LABELS.get(r["condition"], r["condition"])
        baseline = "Yes" if _row_is_baseline(r) else ""
        lines.append(
            f"  {i:>2} & {fam} & {cond} & {baseline} & {mean:.2f} & {r['std_score']:.2f} \\\\"
        )
    return "\n".join(lines)


def _row_is_baseline(row: dict) -> bool:
    if "is_baseline" in row and row["is_baseline"] != "":
        return str(row["is_baseline"]).lower() == "true"
    return is_baseline_condition(row["family"], row["condition"])


def _render(rows: List[dict], label: str, caption: str) -> str:
    body = _table_body(rows)
    return (
        "\\begin{table}[t]\n"
        "\\small\n"
        "\\centering\n"
        "\\begin{tabular}{rlllcc}\n"
        "\\hline\n"
        "Rank & Family & Condition & Baseline & Mean & SD \\\\\n"
        "\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        f"\\caption{{\\label{{{label}}} {caption}}}\n"
        "\\end{table}\n"
    )


def _write_ranked_tsv(path: Path, rows: List[dict]) -> None:
    fieldnames = [
        "rank",
        "family",
        "condition",
        "baseline_condition",
        "is_baseline",
        "mean_score",
        "std_score",
        "min_score",
        "max_score",
        "scores",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for rank, row in enumerate(rows, 1):
            writer.writerow(
                {
                    "rank": rank,
                    "family": row["family"],
                    "condition": row["condition"],
                    "baseline_condition": baseline_condition(row["family"]),
                    "is_baseline": "true" if _row_is_baseline(row) else "false",
                    "mean_score": f"{row['mean_score']:.2f}",
                    "std_score": f"{row['std_score']:.2f}",
                    "min_score": row.get("min_score", ""),
                    "max_score": row.get("max_score", ""),
                    "scores": row.get("scores", ""),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ranked AIHL LaTeX table.")
    parser.add_argument(
        "--input",
        default="exploratory_experiments/generated/tables/aihl_aggregated.tsv",
        help="Aggregated results TSV (default: exploratory_experiments/generated/tables/aihl_aggregated.tsv).",
    )
    parser.add_argument(
        "--output",
        default="exploratory_experiments/generated/tables/aihl_scores_table.tex",
        help="Output .tex file (default: exploratory_experiments/generated/tables/aihl_scores_table.tex).",
    )
    parser.add_argument(
        "--ranked-output",
        default="exploratory_experiments/generated/tables/aihl_scores_ranked.tsv",
        help="Output ranked TSV (default: exploratory_experiments/generated/tables/aihl_scores_ranked.tsv).",
    )
    parser.add_argument(
        "--label",
        default="tab:aihl_scores",
        help="LaTeX label for the table (default: tab:aihl_scores).",
    )
    parser.add_argument(
        "--caption",
        default=(
            "All experimental conditions ranked by mean AIHL plausibility score "
            "(1--4 scale), averaged over three independently drawn simulation seeds. "
            "SD is the standard deviation across the three runs. "
            "The Baseline column marks the family-specific reference "
            "condition used for baseline comparisons. "
            "Horizontal rules separate three broad bands: conditions at or above "
            "3.0 (top), conditions between 2.5 and 3.0 (middle), and conditions "
            "below 2.5 (bottom)."
        ),
        help="Table caption.",
    )
    args = parser.parse_args()

    rows = _load(Path(args.input))
    rows.sort(key=lambda r: (-r["mean_score"], r["family"], r["condition"]))

    tex = _render(rows, args.label, args.caption)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex)
    print(f"Wrote {len(rows)}-row table to {out}")

    ranked_out = Path(args.ranked_output)
    _write_ranked_tsv(ranked_out, rows)
    print(f"Wrote {len(rows)}-row ranked TSV to {ranked_out}")


if __name__ == "__main__":
    main()
