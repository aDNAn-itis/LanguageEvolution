"""Summarize simulation runs with paper-friendly comparable metrics.

Example:
  python -m analysis.basic_behaviour_summary \
    --run-dir data/default \
    --output data/default/basic_behaviour_summary.tsv

  python -m analysis.basic_behaviour_summary \
    --runs-glob 'data/my_batch/*' \
    --output data/my_batch/summary.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from analysis.posthoc_signature_conditional_entropy import (
    mean_signature_conditional_entropy_for_lexicon_paths,
)


_LEXICON_RE = re.compile(r"agent_(?P<agent>\d+)_(?P<tick>\d+)_lexicon\.txt$")


def _load_wide_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r") as stm:
        return list(csv.DictReader(stm, delimiter="\t"))


def _safe_float(value: Optional[str]) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _safe_int(value: Optional[str]) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _find_run_dirs(
    run_dirs: Sequence[str],
    runs_glob: Optional[str],
) -> List[Path]:
    paths = [Path(p) for p in run_dirs]
    if runs_glob:
        paths.extend(sorted(Path().glob(runs_glob)))
    resolved = []
    seen = set()
    for path in paths:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        resolved.append(path)
    return resolved


def _group_lexicons_by_tick(agent_lex_dir: Path) -> Dict[int, Dict[int, Path]]:
    grouped: Dict[int, Dict[int, Path]] = {}
    if not agent_lex_dir.exists():
        return grouped
    for path in sorted(agent_lex_dir.glob("agent_*_*_lexicon.txt")):
        match = _LEXICON_RE.match(path.name)
        if not match:
            continue
        agent_id = int(match.group("agent"))
        tick = int(match.group("tick"))
        grouped.setdefault(tick, {})[agent_id] = path
    return grouped


def _parse_lexicon(path: Path) -> Tuple[List[str], Optional[int], int, int]:
    forms: List[str] = []
    component_id: Optional[int] = None
    num_stems = 0
    num_slots = 0
    with path.open("r") as stm:
        for line in stm:
            toks = line.rstrip("\n").split("\t")
            if len(toks) < 9:
                continue
            row_forms = toks[6].split(" ") if toks[6] else []
            forms.extend(row_forms)
            num_stems += 1
            num_slots = max(num_slots, len(row_forms))
            if component_id is None:
                component_id = _safe_int(toks[8])
    return forms, component_id, num_stems, num_slots


def _summarize_final_lexicons(
    final_lexicons: Dict[int, Path],
) -> Dict[str, float]:
    if not final_lexicons:
        return {}

    agent_forms: Dict[int, List[str]] = {}
    agent_components: Dict[int, Optional[int]] = {}
    num_cells = 0
    num_stems = 0
    num_slots = 0

    for agent_id, path in final_lexicons.items():
        forms, component_id, stems, slots = _parse_lexicon(path)
        agent_forms[agent_id] = forms
        agent_components[agent_id] = component_id
        num_cells = max(num_cells, len(forms))
        num_stems = max(num_stems, stems)
        num_slots = max(num_slots, slots)

    agents = sorted(agent_forms.keys())
    pairwise: List[float] = []
    within_component: List[float] = []
    between_component: List[float] = []

    for left, right in combinations(agents, 2):
        forms_left = agent_forms[left]
        forms_right = agent_forms[right]
        cells = min(len(forms_left), len(forms_right))
        if cells <= 0:
            continue
        dist = sum(
            1 for f_left, f_right in zip(forms_left[:cells], forms_right[:cells]) if f_left != f_right
        ) / float(cells)
        pairwise.append(dist)
        c_left = agent_components.get(left)
        c_right = agent_components.get(right)
        if c_left is not None and c_right is not None:
            if c_left == c_right:
                within_component.append(dist)
            else:
                between_component.append(dist)

    unique_components = {
        component_id for component_id in agent_components.values() if component_id is not None
    }

    return {
        "num_agents": float(len(agents)),
        "num_stems": float(num_stems),
        "num_slots": float(num_slots),
        "num_cells": float(num_cells),
        "num_final_components": float(len(unique_components)) if unique_components else float("nan"),
        "final_mean_pairwise_distance": (
            sum(pairwise) / len(pairwise) if pairwise else float("nan")
        ),
        "final_mean_within_component_distance": (
            sum(within_component) / len(within_component)
            if within_component
            else float("nan")
        ),
        "final_mean_between_component_distance": (
            sum(between_component) / len(between_component)
            if between_component
            else float("nan")
        ),
    }


def _first_tick_at_or_below(
    values: Sequence[Tuple[int, float]],
    threshold: float,
) -> Optional[int]:
    for tick, value in values:
        if not math.isnan(value) and value <= threshold:
            return tick
    return None


def _summarize_pop_stats(
    rows: List[Dict[str, str]],
    *,
    num_agents: Optional[int],
    num_cells: Optional[int],
) -> Dict[str, float]:
    if not rows:
        return {}

    initial = rows[0]
    final = rows[-1]
    summary: Dict[str, float] = {
        "initial_clashing_forms": _safe_float(initial.get("clashing_forms")),
        "final_clashing_forms": _safe_float(final.get("clashing_forms")),
        "initial_complexity_population": _safe_float(initial.get("complexity_population")),
        "final_complexity_population": _safe_float(final.get("complexity_population")),
        "initial_entropy_population": _safe_float(
            initial.get("stem_alternation_entropy_population")
        ),
        "final_entropy_population": _safe_float(
            final.get("stem_alternation_entropy_population")
        ),
        "final_cumulative_transfers": _safe_float(final.get("transfers")),
    }

    peak_transfer = float("-inf")
    peak_transfer_tick: Optional[int] = None
    transfer_auc = 0.0
    normalized_series: List[Tuple[int, float]] = []

    denom = None
    if num_agents and num_cells and num_agents >= 2 and num_cells > 0:
        denom = math.comb(int(num_agents), 2) * int(num_cells)

    for row in rows:
        tick = _safe_int(row.get("tick"))
        transfers_per_tick = _safe_float(row.get("transfers_per_tick"))
        if tick is not None and not math.isnan(transfers_per_tick):
            transfer_auc += transfers_per_tick
            if transfers_per_tick > peak_transfer:
                peak_transfer = transfers_per_tick
                peak_transfer_tick = tick
        if denom:
            raw_clashing = _safe_float(row.get("clashing_forms"))
            if tick is not None and not math.isnan(raw_clashing):
                normalized_series.append((tick, raw_clashing / float(denom)))

    summary["peak_transfers_per_tick"] = peak_transfer if peak_transfer > float("-inf") else float("nan")
    summary["tick_peak_transfers_per_tick"] = (
        float(peak_transfer_tick) if peak_transfer_tick is not None else float("nan")
    )
    summary["transfer_auc"] = transfer_auc

    if normalized_series:
        initial_norm = normalized_series[0][1]
        summary["initial_normalized_disagreement"] = initial_norm
        summary["final_normalized_disagreement"] = normalized_series[-1][1]
        summary["min_normalized_disagreement"] = min(value for _, value in normalized_series)
        half_tick = _first_tick_at_or_below(normalized_series, 0.5 * initial_norm)
        tenth_tick = _first_tick_at_or_below(normalized_series, 0.1 * initial_norm)
        summary["tick_half_initial_disagreement"] = (
            float(half_tick) if half_tick is not None else float("nan")
        )
        summary["tick_tenth_initial_disagreement"] = (
            float(tenth_tick) if tenth_tick is not None else float("nan")
        )

    return summary


def _summarize_signature_prevalence(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    rows = _load_wide_tsv(path)
    if not rows:
        return {}
    final = rows[-1]
    values = [
        _safe_float(value)
        for key, value in final.items()
        if key != "tick"
    ]
    values = [value for value in values if not math.isnan(value)]
    if not values:
        return {}
    values_sorted = sorted(values, reverse=True)
    top1 = values_sorted[0]
    top2 = values_sorted[1] if len(values_sorted) > 1 else 0.0
    return {
        "final_signature_richness_ge_0_05": float(sum(value >= 0.05 for value in values)),
        "final_signature_top1_prevalence": top1,
        "final_signature_top2_prevalence": top2,
        "final_signature_top1_minus_top2": top1 - top2,
    }


def _summarize_signature_conditional_entropy(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    rows = _load_wide_tsv(path)
    if not rows:
        return {}
    initial = _safe_float(rows[0].get("mean_signature_conditional_entropy"))
    final = _safe_float(rows[-1].get("mean_signature_conditional_entropy"))
    summary: Dict[str, float] = {}
    if not math.isnan(initial):
        summary["initial_signature_conditional_entropy"] = initial
    if not math.isnan(final):
        summary["final_signature_conditional_entropy"] = final
    return summary


def _summarize_adoption_stats(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    rows = _load_wide_tsv(path)
    if not rows:
        return {}

    novel_candidates = 0.0
    seen_candidates = 0.0
    novel_adopted = 0.0
    seen_adopted = 0.0
    novel_p_eff_weighted_sum = 0.0
    seen_p_eff_weighted_sum = 0.0

    for row in rows:
        row_novel_candidates = _safe_float(row.get("novel_candidates"))
        row_seen_candidates = _safe_float(row.get("seen_candidates"))
        row_novel_adopted = _safe_float(row.get("novel_adopted"))
        row_seen_adopted = _safe_float(row.get("seen_adopted"))
        row_novel_p_eff_avg = _safe_float(row.get("novel_p_eff_avg"))
        row_seen_p_eff_avg = _safe_float(row.get("seen_p_eff_avg"))

        if not math.isnan(row_novel_candidates):
            novel_candidates += row_novel_candidates
            if not math.isnan(row_novel_p_eff_avg):
                novel_p_eff_weighted_sum += row_novel_candidates * row_novel_p_eff_avg
        if not math.isnan(row_seen_candidates):
            seen_candidates += row_seen_candidates
            if not math.isnan(row_seen_p_eff_avg):
                seen_p_eff_weighted_sum += row_seen_candidates * row_seen_p_eff_avg
        if not math.isnan(row_novel_adopted):
            novel_adopted += row_novel_adopted
        if not math.isnan(row_seen_adopted):
            seen_adopted += row_seen_adopted

    novel_rate = (
        novel_adopted / novel_candidates if novel_candidates > 0.0 else float("nan")
    )
    seen_rate = seen_adopted / seen_candidates if seen_candidates > 0.0 else float("nan")
    novel_p_eff_avg = (
        novel_p_eff_weighted_sum / novel_candidates
        if novel_candidates > 0.0
        else float("nan")
    )
    seen_p_eff_avg = (
        seen_p_eff_weighted_sum / seen_candidates
        if seen_candidates > 0.0
        else float("nan")
    )

    return {
        "overall_novel_candidates": novel_candidates,
        "overall_seen_candidates": seen_candidates,
        "overall_novel_adopted": novel_adopted,
        "overall_seen_adopted": seen_adopted,
        "overall_novel_adoption_rate": novel_rate,
        "overall_seen_adoption_rate": seen_rate,
        "overall_novel_minus_seen_adoption_rate": (
            novel_rate - seen_rate
            if not math.isnan(novel_rate) and not math.isnan(seen_rate)
            else float("nan")
        ),
        "overall_novel_p_eff_avg": novel_p_eff_avg,
        "overall_seen_p_eff_avg": seen_p_eff_avg,
    }


def summarize_run(run_dir: Path) -> Dict[str, object]:
    pop_stats_path = run_dir / "pop_stats" / "pop_statistics.txt"
    if not pop_stats_path.exists():
        raise FileNotFoundError(f"Missing pop statistics: {pop_stats_path}")

    agent_lex_dir = run_dir / "agent_stats" / "lexicons"
    grouped_lexicons = _group_lexicons_by_tick(agent_lex_dir)

    lexicon_summary: Dict[str, float] = {}
    if grouped_lexicons:
        final_tick = max(grouped_lexicons.keys())
        lexicon_summary = _summarize_final_lexicons(grouped_lexicons[final_tick])

    pop_rows = _load_wide_tsv(pop_stats_path)
    num_agents = int(lexicon_summary["num_agents"]) if "num_agents" in lexicon_summary else None
    num_cells = int(lexicon_summary["num_cells"]) if "num_cells" in lexicon_summary else None
    pop_summary = _summarize_pop_stats(
        pop_rows,
        num_agents=num_agents,
        num_cells=num_cells,
    )

    sig_summary = _summarize_signature_prevalence(
        run_dir / "pop_stats" / "signature_prevalence.tsv"
    )
    signature_ce_summary = _summarize_signature_conditional_entropy(
        run_dir / "pop_stats" / "signature_conditional_entropy_from_lexicons.tsv"
    )
    if grouped_lexicons:
        initial_tick = min(grouped_lexicons.keys())
        final_tick = max(grouped_lexicons.keys())
        if "initial_signature_conditional_entropy" not in signature_ce_summary:
            initial_ce = mean_signature_conditional_entropy_for_lexicon_paths(
                grouped_lexicons[initial_tick].values()
            )
            if not math.isnan(initial_ce):
                signature_ce_summary["initial_signature_conditional_entropy"] = initial_ce
        if "final_signature_conditional_entropy" not in signature_ce_summary:
            final_ce = mean_signature_conditional_entropy_for_lexicon_paths(
                grouped_lexicons[final_tick].values()
            )
            if not math.isnan(final_ce):
                signature_ce_summary["final_signature_conditional_entropy"] = final_ce
    adoption_summary = _summarize_adoption_stats(
        run_dir / "agent_stats" / "adoption_stats.tsv"
    )

    summary: Dict[str, object] = {
        "run_dir": str(run_dir),
    }
    summary.update(lexicon_summary)
    summary.update(pop_summary)
    summary.update(sig_summary)
    summary.update(signature_ce_summary)
    summary.update(adoption_summary)
    return summary


def _format_value(value: object) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6f}"
    return str(value)


def _write_tsv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row.keys()})
    if "run_dir" in columns:
        columns.remove("run_dir")
        columns = ["run_dir"] + columns
    with path.open("w") as stm:
        stm.write("\t".join(columns) + "\n")
        for row in rows:
            stm.write("\t".join(_format_value(row.get(col, "")) for col in columns) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize simulation runs with comparable metrics.")
    parser.add_argument(
        "--run-dir",
        action="append",
        default=[],
        help="Path to a single run directory; may be supplied multiple times.",
    )
    parser.add_argument(
        "--runs-glob",
        help="Glob for multiple run directories, e.g. 'data/my_batch/*'.",
    )
    parser.add_argument(
        "--output",
        help="Optional TSV output path. If omitted, print to stdout.",
    )
    args = parser.parse_args()

    run_dirs = _find_run_dirs(args.run_dir, args.runs_glob)
    if not run_dirs:
        raise SystemExit("No run directories found.")

    summaries = [summarize_run(run_dir) for run_dir in run_dirs]

    if args.output:
        _write_tsv(Path(args.output), summaries)
        print(str(Path(args.output).resolve()))
        return

    columns = sorted({key for row in summaries for key in row.keys()})
    if "run_dir" in columns:
        columns.remove("run_dir")
        columns = ["run_dir"] + columns
    print("\t".join(columns))
    for row in summaries:
        print("\t".join(_format_value(row.get(col, "")) for col in columns))


if __name__ == "__main__":
    main()
