#!/usr/bin/env python3
"""Fit simple shape summaries to ranked signature distributions."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from dataset_io.output import SIGNATURE_DISTRIBUTION_FILENAME, make_run_timestamp
from paths import DATA_ROOT, FIGURES_ROOT, PROJECT_ROOT
from plots import plot_grouped_metric_bars
from utils import ensure_directory


@dataclass(frozen=True)
class RunSpec:
    language: str
    method: str
    input_path: Path


LANGUAGE_LABELS = {
    "estonian": "Estonian",
    "finnish": "Finnish",
    "french": "French",
    "hungarian": "Hungarian",
    "italian": "Italian",
    "latin": "Latin",
}

METHOD_LABELS = {
    "rule_based": "Rule-based",
    "rule-based": "Rule-based",
    "llm": "LLM",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit power law shape parameters to signature distributions",
    )
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        metavar=("LANGUAGE", "METHOD", "INPUT"),
        required=True,
        help="Distribution triple: language, method label, distribution CSV or run directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for CSV/JSON/Markdown/LaTeX outputs",
    )
    parser.add_argument(
        "--figure-output",
        type=Path,
        default=None,
        help="Optional explicit output path for the grouped alpha figure",
    )
    parser.add_argument(
        "--figure-title",
        default="Power law shape by language and method",
        help="Title for the grouped alpha figure",
    )
    return parser


def _parse_runs(values: Sequence[Sequence[str]]) -> list[RunSpec]:
    return [
        RunSpec(
            language=str(language).strip().lower(),
            method=str(method).strip().lower(),
            input_path=Path(input_path).expanduser().resolve(),
        )
        for language, method, input_path in values
    ]


def _language_label(value: str) -> str:
    return LANGUAGE_LABELS.get(value, value.replace("_", " ").title())


def _method_label(value: str) -> str:
    return METHOD_LABELS.get(value, value.replace("_", " ").replace("-", " ").title())


def _resolve_distribution_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        candidate = resolved / SIGNATURE_DISTRIBUTION_FILENAME
        if not candidate.exists():
            raise FileNotFoundError(
                f"No {SIGNATURE_DISTRIBUTION_FILENAME} found under {resolved}"
            )
        return candidate
    if not resolved.exists():
        raise FileNotFoundError(f"Distribution file not found: {resolved}")
    return resolved


def _display_path(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _load_probabilities(path: Path) -> np.ndarray:
    table = pd.read_csv(path)
    if "probability" not in table.columns:
        raise KeyError(f"Distribution file missing probability column: {path}")
    probs = table["probability"].to_numpy(dtype=float)
    probs = probs[probs > 0]
    total = float(probs.sum())
    if total <= 0:
        raise ValueError(f"Distribution probabilities sum to zero: {path}")
    return np.sort(probs / total)[::-1]


def _fit_power_law_alpha(probabilities: np.ndarray) -> tuple[float, float, float]:
    if probabilities.size < 2:
        return 0.0, 0.0, 0.0
    ranks = np.arange(1, probabilities.size + 1, dtype=float)
    x = np.log(ranks)
    y = np.log(probabilities)
    slope, intercept = np.polyfit(x, y, 1)
    alpha = -float(slope)
    if not np.isfinite(alpha):
        alpha = 0.0
    if abs(alpha) < 1e-12:
        alpha = 0.0
    fitted = np.exp(intercept + slope * x)
    fitted = fitted / fitted.sum()
    rmse = float(np.sqrt(np.mean((np.log(probabilities) - np.log(fitted)) ** 2)))
    ss_res = float(np.sum((y - np.log(fitted)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    if not np.isfinite(r2):
        r2 = 0.0
    if not np.isfinite(rmse):
        rmse = 0.0
    return alpha, r2, rmse


def _format_decimal(value: object, digits: int = 3) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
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


def _write_markdown_table(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
) -> None:
    ensure_directory(path.parent)
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_latex_table(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    caption: str,
    label: str,
) -> None:
    ensure_directory(path.parent)
    column_spec = "l" + "r" * max(len(headers) - 1, 0)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{{_latex_escape(caption)}}}",
        rf"\label{{{_latex_escape(label)}}}",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\hline",
        " & ".join(_latex_escape(header) for header in headers) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(" & ".join(_latex_escape(value) for value in row) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_table_bundle(raw_table: pd.DataFrame, output_dir: Path) -> dict[str, str]:
    csv_path = output_dir / "power_law_shape_fits.csv"
    md_path = output_dir / "power_law_shape_fits.md"
    tex_path = output_dir / "power_law_shape_fits.tex"

    raw_table.to_csv(csv_path, index=False)
    display = pd.DataFrame(
        {
            "Language": raw_table["language_label"],
            "Method": raw_table["method_label"],
            "Signature types": raw_table["n_types"].map(_format_decimal),
            "Power law alpha": raw_table["power_law_alpha"].map(_format_decimal),
            "Log-R^2": raw_table["power_law_r2_log"].map(_format_decimal),
            "Log-RMSE": raw_table["power_law_rmse_log"].map(_format_decimal),
        }
    )
    headers = list(display.columns)
    rows = display.astype(str).values.tolist()
    _write_markdown_table(md_path, headers, rows)
    _write_latex_table(
        tex_path,
        headers,
        rows,
        caption="Power law shape fits for ranked stem-signature distributions.",
        label="tab:power-law-shape-fits",
    )
    return {
        "csv": str(csv_path),
        "markdown": str(md_path),
        "latex": str(tex_path),
    }


def _render_figure(
    raw_table: pd.DataFrame,
    *,
    figure_output: Path,
    figure_title: str,
) -> bool:
    methods = [label for _, label in sorted(
        {
            row["method_rank"]: row["method_label"]
            for _, row in raw_table.iterrows()
        }.items()
    )]
    table = raw_table.sort_values(
        ["language_label", "method_rank"],
    ).copy()
    pivot = (
        table.pivot(index="language_label", columns="method_label", values="power_law_alpha")
        .reset_index()
        .rename_axis(columns=None)
    )
    metric_columns = [method for method in methods if method in pivot.columns]
    values = pivot[metric_columns].to_numpy(dtype=float) if metric_columns else np.array([])
    finite_values = values[np.isfinite(values)]
    upper_limit = max(1.0, float(finite_values.max()) * 1.15) if finite_values.size else 1.0
    return plot_grouped_metric_bars(
        pivot,
        figure_output,
        label_column="language_label",
        metric_columns=metric_columns,
        legend_labels=metric_columns,
        colors=("#1d3557", "#e76f51", "#2a9d8f", "#8d99ae"),
        ylabel="Power law shape parameter (alpha)",
        title=figure_title,
        value_fmt="{:.2f}",
        y_limits=(0.0, upper_limit),
        dpi=180,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    runs = _parse_runs(args.run)
    timestamp = make_run_timestamp()

    output_dir = ensure_directory(
        args.output_dir or (DATA_ROOT / "analysis" / "distribution_shape" / timestamp)
    )
    figure_output = (
        args.figure_output.expanduser().resolve()
        if args.figure_output is not None
        else (FIGURES_ROOT / "main" / timestamp / "power_law_shape_alpha.png").resolve()
    )
    ensure_directory(figure_output.parent)

    rows: list[dict[str, object]] = []
    method_rank = {
        method: idx for idx, method in enumerate(
            dict.fromkeys(run.method for run in runs)
        )
    }
    for run in runs:
        distribution_path = _resolve_distribution_path(run.input_path)
        probs = _load_probabilities(distribution_path)
        alpha, r2, rmse = _fit_power_law_alpha(probs)
        rows.append(
            {
                "language": run.language,
                "language_label": _language_label(run.language),
                "method": run.method,
                "method_label": _method_label(run.method),
                "method_rank": method_rank[run.method],
                "n_types": int(probs.size),
                "power_law_alpha": alpha,
                "power_law_r2_log": r2,
                "power_law_rmse_log": rmse,
                "input_path": _display_path(distribution_path),
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit("No distribution runs provided.")
    table = table.sort_values(["language_label", "method_rank"]).reset_index(drop=True)

    table_outputs = _write_table_bundle(table, output_dir)
    figure_written = _render_figure(
        table,
        figure_output=figure_output,
        figure_title=args.figure_title,
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": [
            {
                "language": run.language,
                "method": run.method,
                "input_path": _display_path(_resolve_distribution_path(run.input_path)),
            }
            for run in runs
        ],
        "table_outputs": {
            key: _display_path(Path(value)) for key, value in table_outputs.items()
        },
        "figure_output": _display_path(figure_output) if figure_written else None,
        "fit_note": (
            "Power law alpha is estimated by ordinary least squares in log rank-frequency space "
            f"over the probability column of {SIGNATURE_DISTRIBUTION_FILENAME}."
        ),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Distribution-shape table written: {table_outputs['csv']}")
    if figure_written:
        print(f"Distribution-shape figure written: {figure_output}")
    print(f"Summary written: {summary_path}")


if __name__ == "__main__":  # pragma: no cover
    main()
