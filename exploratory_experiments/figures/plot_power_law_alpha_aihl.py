"""Join stem-signature power-law alpha estimates to AIHL scores.

The alpha estimates are the run-level representative summaries written by
exploratory_experiments/tables/power_law_stem_alternation.py
(--representatives-output). This script joins them to the per-run AIHL
results on (family, condition, seed), then reports condition-level alpha
summaries over exactly the same three seeds that were scored by AIHL.

Two condition tables are written:

* raw: all 50 experimental conditions, matching the family-baseline AIHL table.
* clean: repeated global-default simulator baselines collapsed into one pooled
  row, matching generate_aihl_clean_table.py.

Example:
  python -m exploratory_experiments.figures.plot_power_law_alpha_aihl
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

from exploratory_experiments.figures.plot_final_system_counts import FAMILY_COLORS
from exploratory_experiments.figures.plot_aihl_scores import CONDITION_LABELS, FAMILY_LABELS


DEFAULT_KEY = ("baseline", "default_simulator")
EMPIRICAL_ALPHA_BAND = (2.0, 4.0)
GLOBAL_DEFAULT_BASELINE_CONDITIONS = frozenset(
    {
        ("adoption_method", "bernoulli"),
        ("bernoulli_novelty", "novelty_0"),
        ("bernoulli_probability", "p_0_05"),
        ("birth_death", "none"),
        ("compression", "drastic_thresh_0_6"),
        ("compression_threshold", "drastic_thresh_0_6"),
        ("form_targeting", "cell_only"),
        ("population_size", "n_20"),
        ("population_split", "components_1"),
        ("scheduler", "sync"),
        ("topology", "scale_free_m_2"),
        ("utterance_length", "u_100"),
    }
)

SERIES = (
    ("aihl_alpha", "AIHL-scored representative", "#d62728", "o"),
    ("medoid_alpha", "Medoid", "#1f77b4", "o"),
    ("popmean_alpha", "Population mean", "#2ca02c", "o"),
)


def _load_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _load_tsv_many(paths: Sequence[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in paths:
        rows.extend(_load_tsv(path))
    return rows


def _safe_float(value: object) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def _plain_label(label: str) -> str:
    replacements = {
        "$": "",
        "\\ ": " ",
        "\\approx": "approx.",
        "\\theta": "theta",
        "\\mu": "mu",
        "\\sigma": "sigma",
        "\\H{o}": "o",
        "\\'": "'",
        "\\": "",
    }
    for source, target in replacements.items():
        label = label.replace(source, target)
    return label


def _family_label(family: str) -> str:
    if family == DEFAULT_KEY[0]:
        return "Baseline"
    return FAMILY_LABELS.get(family, family.replace("_", " ").title())


def _condition_label(condition: str) -> str:
    if condition == DEFAULT_KEY[1]:
        return "Default simulator"
    return _plain_label(CONDITION_LABELS.get(condition, condition.replace("_", " ")))


def _display_label(family: str, condition: str) -> str:
    if (family, condition) == DEFAULT_KEY:
        return "Default simulator"
    return f"{_family_label(family)}: {_condition_label(condition)}"


def _collapse_key(family: str, condition: str) -> Tuple[str, str]:
    if (family, condition) in GLOBAL_DEFAULT_BASELINE_CONDITIONS:
        return DEFAULT_KEY
    return family, condition


def join_per_run(
    alpha_rows: Iterable[Dict[str, str]],
    aihl_rows: Iterable[Dict[str, str]],
) -> Tuple[List[Dict[str, object]], List[Tuple[str, str, str]]]:
    alpha_by_key = {
        (row["family"], row["condition"], row["seed"]): row for row in alpha_rows
    }
    joined: List[Dict[str, object]] = []
    missing: List[Tuple[str, str, str]] = []

    for score_row in aihl_rows:
        key = (score_row["family"], score_row["condition"], score_row["seed"])
        alpha_row = alpha_by_key.get(key)
        if alpha_row is None:
            missing.append(key)
            continue

        family, condition, seed = key
        joined.append(
            {
                "family": family,
                "condition": condition,
                "seed": seed,
                "final_score": _safe_float(score_row["final_score"]),
                "n_components": _safe_float(alpha_row["n_components"]),
                "aihl_alpha": _safe_float(alpha_row["aihl_alpha"]),
                "aihl_r2_log": _safe_float(alpha_row["aihl_r2_log"]),
                "aihl_signature_types": _safe_float(alpha_row["aihl_signature_types"]),
                "aihl_agents": alpha_row["aihl_agents"],
                "medoid_alpha": _safe_float(alpha_row["medoid_alpha"]),
                "medoid_r2_log": _safe_float(alpha_row["medoid_r2_log"]),
                "medoid_signature_types": _safe_float(alpha_row["medoid_signature_types"]),
                "medoid_agents": alpha_row["medoid_agents"],
                "popmean_alpha": _safe_float(alpha_row["popmean_alpha"]),
                "popmean_alpha_std": _safe_float(alpha_row["popmean_alpha_std"]),
                "popmean_r2_log": _safe_float(alpha_row["popmean_r2_log"]),
                "popmean_signature_types": _safe_float(alpha_row["popmean_signature_types"]),
                "run_dir": alpha_row["run_dir"],
            }
        )
    return joined, missing


def _mean(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def _sample_sd(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    return float(arr.std(ddof=1)) if arr.size > 1 else float("nan")


def _population_sd(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    return float(arr.std(ddof=0)) if arr.size else float("nan")


def _ci95(values: Sequence[float]) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    n = int(arr.size)
    if n == 0:
        nan = float("nan")
        return nan, nan, nan
    mean = float(arr.mean())
    if n == 1:
        return mean, float("nan"), float("nan")
    sem = float(arr.std(ddof=1)) / math.sqrt(n)
    half = float(stats.t.ppf(0.975, n - 1)) * sem
    return mean, mean - half, mean + half


def summarize_conditions(
    rows: Sequence[Dict[str, object]], *, collapse_defaults: bool
) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    sources: Dict[Tuple[str, str], set[str]] = defaultdict(set)

    for row in rows:
        family = str(row["family"])
        condition = str(row["condition"])
        key = _collapse_key(family, condition) if collapse_defaults else (family, condition)
        grouped[key].append(row)
        sources[key].add(f"{family}/{condition}")

    summaries: List[Dict[str, object]] = []
    for (family, condition), bucket in grouped.items():
        scores = [_safe_float(row["final_score"]) for row in bucket]
        entry: Dict[str, object] = {
            "family": family,
            "condition": condition,
            "display_family": _family_label(family),
            "display_condition": _condition_label(condition),
            "display_label": _display_label(family, condition),
            "n_runs": len(bucket),
            "mean_score": _mean(scores),
            "std_score": _population_sd(scores),
            "min_score": min(scores),
            "max_score": max(scores),
            "mean_n_components": _mean([_safe_float(row["n_components"]) for row in bucket]),
            "collapsed_from": ";".join(sorted(sources[(family, condition)])),
        }

        for series, _label, _colour, _marker in SERIES:
            values = [_safe_float(row[series]) for row in bucket]
            mean, lo, hi = _ci95(values)
            prefix = series.replace("_alpha", "")
            entry[f"{prefix}_alpha_mean"] = mean
            entry[f"{prefix}_alpha_sd"] = _sample_sd(values)
            entry[f"{prefix}_alpha_ci95_lo"] = lo
            entry[f"{prefix}_alpha_ci95_hi"] = hi
            entry[f"{prefix}_alpha_n"] = len([v for v in values if math.isfinite(v)])

            r2_key = f"{prefix}_r2_log"
            ntypes_key = f"{prefix}_signature_types"
            if r2_key in bucket[0]:
                entry[f"{prefix}_r2_log_mean"] = _mean(
                    [_safe_float(row[r2_key]) for row in bucket]
                )
            if ntypes_key in bucket[0]:
                entry[f"{prefix}_signature_types_mean"] = _mean(
                    [_safe_float(row[ntypes_key]) for row in bucket]
                )

        summaries.append(entry)

    summaries.sort(
        key=lambda row: (
            -float(row["mean_score"]),
            str(row["family"]),
            str(row["condition"]),
        )
    )
    ranked: List[Dict[str, object]] = []
    for rank, row in enumerate(summaries, 1):
        ranked_row: Dict[str, object] = {"rank": rank}
        ranked_row.update(row)
        ranked.append(ranked_row)
    return ranked


def _write_tsv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_format_value(row.get(col, "")) for col in columns])


def _format_value(value: object, digits: int = 6) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def _latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def write_latex_table(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\small",
        r"\centering",
        r"\begin{tabular}{rllrrrr}",
        r"\hline",
        r"Rank & Family & Condition & AIHL & $\alpha_{\mathrm{AIHL}}$ & $\alpha_{\mathrm{medoid}}$ & $\alpha_{\mathrm{pop}}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            "  "
            f"{int(row['rank']):>2} & "
            f"{_latex_escape(row['display_family'])} & "
            f"{_latex_escape(row['display_condition'])} & "
            f"{float(row['mean_score']):.2f} & "
            f"{float(row['aihl_alpha_mean']):.2f} & "
            f"{float(row['medoid_alpha_mean']):.2f} & "
            f"{float(row['popmean_alpha_mean']):.2f} \\\\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            (
                r"\caption{\label{tab:aihl_power_law_alpha} "
                r"AIHL scores with matched power-law exponents for ranked "
                r"stem-alternation signature distributions. Alpha is estimated "
                r"on the same AIHL-scored simulation seeds by fitting "
                r"$p(r)\propto r^{-\alpha}$ in log-rank/log-probability space.}"
            ),
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_readme(
    path: Path,
    *,
    alpha_inputs: Sequence[Path],
    aihl_inputs: Sequence[Path],
    excluded_families: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    input_lines = [f"- Alpha per-run table: `{p}`" for p in alpha_inputs]
    input_lines.extend(f"- AIHL per-run table: `{p}`" for p in aihl_inputs)
    exclusion_lines: List[str] = []
    if excluded_families:
        exclusion_lines = [
            "",
            "Excluded families:",
            "",
            *[f"- `{family}`" for family in excluded_families],
        ]
    path.write_text(
        "\n".join(
            [
                "# Power-Law Alpha / AIHL Join",
                "",
                "This directory joins stem-alternation signature power-law alpha estimates",
                "to AIHL per-run scores.",
                "",
                "Estimator:",
                "",
                "- For each simulation run, signature counts are normalized to probabilities,",
                "  sorted by descending frequency, and ranked.",
                "- Alpha is estimated by OLS in log-rank/log-probability space:",
                "  `p(r) proportional to r^-alpha`, so `alpha = -slope`.",
                "- Condition summaries average alpha over exactly the AIHL-scored seeds,",
                "  not over all available simulator seeds.",
                "- Multi-component runs use the same run-level convention as",
                "  `exploratory_experiments/tables/power_law_stem_alternation.py`: mean",
                "  over the representatives for each component/dialect.",
                "",
                "Inputs:",
                "",
                *input_lines,
                *exclusion_lines,
                "",
                "Outputs:",
                "",
                "- `per_run_joined.tsv`: joined AIHL-scored runs before condition collapsing.",
                "- `condition_summary_raw.tsv`: raw condition summaries.",
                "- `condition_summary_clean.tsv`: rows after pooling repeated default",
                "  simulator baselines and applying any family exclusions.",
                "- `condition_summary_clean.tex`: compact LaTeX table.",
                "- `correlations_clean.tsv`: alpha/AIHL correlations for the clean rows.",
                "- `alpha_vs_aihl_clean.png` and `.pdf`: three-panel scatter plot.",
                "- `alpha_vs_aihl_aihl_scored.png` and `.pdf`: single-panel plot",
                "  using only the AIHL-scored representative alpha.",
                "- `alpha_vs_aihl_aihl_scored_by_family.png` and `.pdf`: single-panel",
                "  plot coloured by the final-system-count family palette.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def correlations(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    y = np.asarray([_safe_float(row["mean_score"]) for row in rows], dtype=float)
    for series, label, _colour, _marker in SERIES:
        col = f"{series.replace('_alpha', '')}_alpha_mean"
        x = np.asarray([_safe_float(row[col]) for row in rows], dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        if int(mask.sum()) < 3:
            pearson_r = pearson_p = spearman_r = spearman_p = float("nan")
        else:
            pearson = stats.pearsonr(x[mask], y[mask])
            spearman = stats.spearmanr(x[mask], y[mask])
            pearson_r = float(pearson.statistic)
            pearson_p = float(pearson.pvalue)
            spearman_r = float(spearman.statistic)
            spearman_p = float(spearman.pvalue)
        out.append(
            {
                "alpha_series": series,
                "label": label,
                "n_conditions": int(mask.sum()),
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_rho": spearman_r,
                "spearman_p": spearman_p,
            }
        )
    return out


def plot_alpha_vs_aihl(rows: Sequence[Dict[str, object]], output: Path) -> None:
    if not rows:
        return

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), sharey=True)
    y = np.asarray([_safe_float(row["mean_score"]) for row in rows], dtype=float)
    is_default = np.asarray(
        [(row["family"], row["condition"]) == DEFAULT_KEY for row in rows], dtype=bool
    )

    for ax, (series, label, colour, marker) in zip(axes, SERIES):
        col = f"{series.replace('_alpha', '')}_alpha_mean"
        x = np.asarray([_safe_float(row[col]) for row in rows], dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        xv = x[valid]
        yv = y[valid]
        dv = is_default[valid]

        ax.axvspan(*EMPIRICAL_ALPHA_BAND, color="#2ca02c", alpha=0.07, zorder=0)
        ax.scatter(
            xv[~dv],
            yv[~dv],
            s=36,
            c=colour,
            marker=marker,
            alpha=0.80,
            edgecolors="black",
            linewidths=0.35,
            zorder=2,
        )
        if dv.any():
            ax.scatter(
                xv[dv],
                yv[dv],
                s=78,
                c="#f28e2b",
                marker="o",
                alpha=0.95,
                edgecolors="black",
                linewidths=0.55,
                zorder=3,
            )

        if xv.size >= 2 and float(np.min(xv)) != float(np.max(xv)):
            fit = stats.linregress(xv, yv)
            x_line = np.linspace(float(np.min(xv)), float(np.max(xv)), 100)
            ax.plot(
                x_line,
                fit.intercept + fit.slope * x_line,
                color="#333333",
                linewidth=1.1,
                alpha=0.65,
                zorder=1,
            )

        corr = correlations(rows)
        corr_by_series = {row["alpha_series"]: row for row in corr}
        rho = _safe_float(corr_by_series[series]["spearman_rho"])
        pval = _safe_float(corr_by_series[series]["spearman_p"])
        ax.set_title(f"{label}\nSpearman rho={rho:.2f}, p={pval:.3f}", fontsize=9.0)
        ax.set_xlabel(r"Power-law exponent $\alpha$")
        ax.grid(True, alpha=0.22)

    axes[0].set_ylabel("Mean AIHL plausibility score")
    axes[0].set_ylim(1.35, 3.7)
    handles = [
        Line2D([0], [0], marker="o", linestyle="", color="#555555",
               markerfacecolor="#777777", markeredgecolor="black", markersize=5,
               label="Condition"),
        Line2D([0], [0], marker="o", linestyle="", color="#555555",
               markerfacecolor="#f28e2b", markeredgecolor="black", markersize=6,
               label="Baseline"),
        matplotlib.patches.Patch(
            facecolor="#2ca02c",
            alpha=0.12,
            label=f"Empirical band {EMPIRICAL_ALPHA_BAND[0]:.0f}-{EMPIRICAL_ALPHA_BAND[1]:.0f}",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.2)
    fig.suptitle(
        "Stem-alternation signature shape vs. AIHL plausibility\n"
        "Condition means over the same AIHL-scored seeds",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.90))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_single_alpha_vs_aihl(
    rows: Sequence[Dict[str, object]],
    output: Path,
    *,
    series: str = "aihl_alpha",
) -> None:
    """Plot one alpha series against AIHL score."""
    if not rows:
        return

    series_meta = {key: (label, colour, marker) for key, label, colour, marker in SERIES}
    if series not in series_meta:
        raise ValueError(f"unknown alpha series: {series}")
    label, colour, marker = series_meta[series]
    col = f"{series.replace('_alpha', '')}_alpha_mean"

    x = np.asarray([_safe_float(row[col]) for row in rows], dtype=float)
    y = np.asarray([_safe_float(row["mean_score"]) for row in rows], dtype=float)
    is_default = np.asarray(
        [(row["family"], row["condition"]) == DEFAULT_KEY for row in rows], dtype=bool
    )
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    is_default = is_default[valid]
    if x.size < 3:
        raise ValueError("Need at least three finite rows to plot.")

    corr_by_series = {row["alpha_series"]: row for row in correlations(rows)}
    rho = _safe_float(corr_by_series[series]["spearman_rho"])
    pval = _safe_float(corr_by_series[series]["spearman_p"])
    pearson_r = _safe_float(corr_by_series[series]["pearson_r"])
    pearson_p = _safe_float(corr_by_series[series]["pearson_p"])

    fig, ax = plt.subplots(figsize=(5.7, 4.35))
    ax.axvspan(*EMPIRICAL_ALPHA_BAND, color="#2ca02c", alpha=0.07, zorder=0)
    ax.scatter(
        x[~is_default],
        y[~is_default],
        s=44,
        c=colour,
        marker=marker,
        alpha=0.82,
        edgecolors="black",
        linewidths=0.40,
        label="Condition",
        zorder=2,
    )
    if is_default.any():
        ax.scatter(
            x[is_default],
            y[is_default],
            s=86,
            c="#f28e2b",
            marker="o",
            alpha=0.95,
            edgecolors="black",
            linewidths=0.60,
            label="Baseline",
            zorder=3,
        )

    fit = stats.linregress(x, y)
    x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    ax.plot(
        x_line,
        fit.intercept + fit.slope * x_line,
        color="#333333",
        linewidth=1.25,
        alpha=0.72,
        label="OLS trend",
        zorder=1,
    )

    ax.set_xlabel(r"Power-law exponent $\alpha$")
    ax.set_ylabel("Mean AIHL plausibility score")
    ax.set_ylim(1.35, 3.7)
    ax.grid(True, alpha=0.24)
    ax.legend(loc="best", fontsize=8.0, framealpha=0.92)
    ax.set_title(
        f"{label} alpha vs. AIHL plausibility\n"
        f"Spearman rho={rho:.2f}, p={pval:.3f}; "
        f"Pearson r={pearson_r:.2f}, p={pearson_p:.3f}",
        fontsize=10.0,
    )
    fig.text(
        0.02,
        0.01,
        "Alpha is fit on the exact AIHL-scored simulation seeds. "
        f"Green band marks empirical alpha {EMPIRICAL_ALPHA_BAND[0]:.0f}-"
        f"{EMPIRICAL_ALPHA_BAND[1]:.0f}.",
        fontsize=7.0,
        color="#555555",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_single_alpha_vs_aihl_by_family(
    rows: Sequence[Dict[str, object]],
    output: Path,
    *,
    series: str = "aihl_alpha",
) -> None:
    """Plot one alpha series against AIHL score, coloured by family."""
    if not rows:
        return

    series_meta = {key: (label, _colour, _marker) for key, label, _colour, _marker in SERIES}
    if series not in series_meta:
        raise ValueError(f"unknown alpha series: {series}")
    _label, _colour, marker = series_meta[series]
    col = f"{series.replace('_alpha', '')}_alpha_mean"

    plot_rows = [
        row
        for row in rows
        if math.isfinite(_safe_float(row[col]))
        and math.isfinite(_safe_float(row["mean_score"]))
    ]
    if len(plot_rows) < 3:
        raise ValueError("Need at least three finite rows to plot.")

    x = np.asarray([_safe_float(row[col]) for row in plot_rows], dtype=float)
    y = np.asarray([_safe_float(row["mean_score"]) for row in plot_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.axvspan(*EMPIRICAL_ALPHA_BAND, color="#2ca02c", alpha=0.07, zorder=0)

    family_order = []
    for row in plot_rows:
        family = str(row["family"])
        if family not in family_order:
            family_order.append(family)

    for family in family_order:
        family_rows = [row for row in plot_rows if str(row["family"]) == family]
        fx = np.asarray([_safe_float(row[col]) for row in family_rows], dtype=float)
        fy = np.asarray([_safe_float(row["mean_score"]) for row in family_rows], dtype=float)
        color = "#666666" if family == DEFAULT_KEY[0] else FAMILY_COLORS.get(family, "#666666")
        ax.scatter(
            fx,
            fy,
            s=48 if family != DEFAULT_KEY[0] else 72,
            c=color,
            marker=marker,
            alpha=0.86 if family != DEFAULT_KEY[0] else 0.95,
            edgecolors="black",
            linewidths=0.42,
            label=_family_label(family),
            zorder=3 if family == DEFAULT_KEY[0] else 2,
        )

    fit = stats.linregress(x, y)
    x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    ax.plot(
        x_line,
        fit.intercept + fit.slope * x_line,
        color="#333333",
        linewidth=1.25,
        alpha=0.72,
        label="OLS trend",
        zorder=1,
    )

    ax.set_xlabel(r"Power-law exponent $\alpha$")
    ax.set_ylabel("Mean AIHL plausibility score")
    ax.set_ylim(1.35, 3.7)
    ax.grid(True, alpha=0.24)
    ax.set_title("Estimated power-law exponent vs. AIHL plausibility", fontsize=11.0)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=7.4,
        framealpha=0.94,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.76, 1.0))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alpha-per-run",
        action="append",
        default=None,
        help=(
            "Per-run representative alpha TSV from "
            "exploratory_experiments.tables.power_law_stem_alternation "
            "(--representatives-output)."
        ),
    )
    parser.add_argument(
        "--aihl-per-run",
        action="append",
        default=None,
        help="Per-run AIHL TSV containing final_score.",
    )
    parser.add_argument(
        "--output-dir",
        default="exploratory_experiments/generated/power_law_alpha_aihl",
        help="Directory for joined tables and figures.",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Family id to exclude from condition summaries/plots. May be repeated.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    alpha_inputs = [
        Path(path)
        for path in (
            args.alpha_per_run
            or ["exploratory_experiments/results/tables/power_law_alpha_per_run.tsv"]
        )
    ]
    aihl_inputs = [
        Path(path)
        for path in (
            args.aihl_per_run
            or ["exploratory_experiments/results/tables/aihl_results_per_run.tsv"]
        )
    ]
    excluded_families = set(args.exclude_family)

    joined, missing = join_per_run(
        _load_tsv_many(alpha_inputs),
        _load_tsv_many(aihl_inputs),
    )
    if missing:
        missing_text = ", ".join("/".join(key) for key in missing[:10])
        raise SystemExit(
            f"Missing {len(missing)} alpha rows for AIHL runs, e.g. {missing_text}"
        )
    if not joined:
        raise SystemExit("No joined AIHL/alpha rows.")

    raw = summarize_conditions(joined, collapse_defaults=False)
    clean = summarize_conditions(joined, collapse_defaults=True)
    if excluded_families:
        raw = [row for row in raw if str(row["family"]) not in excluded_families]
        clean = [row for row in clean if str(row["family"]) not in excluded_families]
    corr = correlations(clean)

    _write_tsv(output_dir / "per_run_joined.tsv", joined)
    _write_tsv(output_dir / "condition_summary_raw.tsv", raw)
    _write_tsv(output_dir / "condition_summary_clean.tsv", clean)
    _write_tsv(output_dir / "correlations_clean.tsv", corr)
    write_latex_table(output_dir / "condition_summary_clean.tex", clean)
    write_readme(
        output_dir / "README.md",
        alpha_inputs=alpha_inputs,
        aihl_inputs=aihl_inputs,
        excluded_families=sorted(excluded_families),
    )
    plot_alpha_vs_aihl(clean, output_dir / "alpha_vs_aihl_clean.png")
    plot_single_alpha_vs_aihl(
        clean,
        output_dir / "alpha_vs_aihl_aihl_scored.png",
        series="aihl_alpha",
    )
    plot_single_alpha_vs_aihl_by_family(
        clean,
        output_dir / "alpha_vs_aihl_aihl_scored_by_family.png",
        series="aihl_alpha",
    )

    print(f"Joined per-run rows: {len(joined)}")
    print(f"Raw condition rows:  {len(raw)}")
    print(f"Clean condition rows:{len(clean)}")
    print(f"Output directory:    {output_dir.resolve()}")


if __name__ == "__main__":
    main()
