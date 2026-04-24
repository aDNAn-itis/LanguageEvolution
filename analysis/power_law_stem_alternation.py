"""Fit power law to stem alternation signature distributions.

A stem alternation distribution is intrinsic to each agent: for a given
agent's lexicon, each stem carries a signature (e.g. "000000", "000001")
describing which stem variant appears in each inflectional slot. The
frequency distribution of those signatures within the lexicon is what we
fit a power law to.

Two summary statistics are computed per run, for comparison:
  - mean_alpha: average of per-agent alphas across all agents
  - centroid_alpha: alpha of the single centroid agent (minimum mean
    pairwise form-distance to all others — the same representative used
    by the AIHL pipeline)

Fitting model: count(rank) ~ rank^{-alpha}, estimated by OLS on
log(count) ~ -alpha * log(rank) + intercept, excluding singleton counts
(count == 1) which are noise-dominated.

Examples:
  python -m analysis.power_law_stem_alternation \\
    --runs-glob 'data/paper_basic_behaviour_default/*/*/*' \\
    --output data/paper_basic_behaviour_default/power_law_per_run.tsv \\
    --aggregated-output data/paper_basic_behaviour_default/power_law_aggregated.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


_PATH_FAMILY_RE = re.compile(r"family=([^/\\]+)")
_PATH_CONDITION_RE = re.compile(r"condition=([^/\\]+)")
_PATH_SEED_RE = re.compile(r"seed=([^/\\]+)")
_LEXICON_FILE_RE = re.compile(r"agent_(?P<agent>\d+)_(?P<tick>\d+)_lexicon\.txt$")


def _parse_path_parts(path: Path) -> Tuple[str, str, str]:
    s = str(path)
    family = (m := _PATH_FAMILY_RE.search(s)) and m.group(1) or ""
    condition = (m := _PATH_CONDITION_RE.search(s)) and m.group(1) or ""
    seed = (m := _PATH_SEED_RE.search(s)) and m.group(1) or ""
    return family, condition, seed


def _fit_power_law_to_counts(counts: List[int]) -> Tuple[float, float, int, int]:
    """OLS power law on rank-frequency signature counts, excluding singletons.

    Returns (alpha, r_squared, n_fitted, n_total).
    """
    n_total = len(counts)
    fitted = [c for c in counts if c > 1]
    if len(fitted) < 2:
        return float("nan"), float("nan"), len(fitted), n_total
    ranks = np.arange(1, len(fitted) + 1, dtype=float)
    slope, _intercept, r, _p, _se = stats.linregress(np.log(ranks), np.log(fitted))
    return -slope, r ** 2, len(fitted), n_total


def _load_final_tick_lexicons(
    run_dir: Path,
) -> Optional[Dict[int, Tuple[List[int], List[str]]]]:
    """Read all agents' lexicons at the final tick.

    Returns Dict[agent_id -> (sig_counts_sorted_desc, forms_flat)], or None.
    sig_counts_sorted_desc: sorted descending counts per signature type.
    forms_flat: all word forms in order (for pairwise distance).
    """
    lex_dir = run_dir / "agent_stats" / "lexicons"
    if not lex_dir.exists():
        return None

    ticks: Dict[int, Dict[int, Path]] = defaultdict(dict)
    for f in lex_dir.glob("agent_*_*_lexicon.txt"):
        m = _LEXICON_FILE_RE.match(f.name)
        if m:
            ticks[int(m.group("tick"))][int(m.group("agent"))] = f
    if not ticks:
        return None

    result: Dict[int, Tuple[List[int], List[str]]] = {}
    for agent_id, f in sorted(ticks[max(ticks)].items()):
        sig_counter: Counter = Counter()
        forms: List[str] = []
        with f.open("r") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 7:
                    sig_counter[parts[2]] += 1
                    forms.extend(parts[6].split() if parts[6] else [])
        if sig_counter:
            result[agent_id] = (
                sorted(sig_counter.values(), reverse=True),
                forms,
            )
    return result or None


def _find_centroid(agent_forms: Dict[int, List[str]]) -> int:
    """Return the agent_id with minimum mean pairwise form-distance to all others."""
    agents = sorted(agent_forms.keys())
    if len(agents) == 1:
        return agents[0]

    sum_dists: Dict[int, float] = {a: 0.0 for a in agents}
    for i, a1 in enumerate(agents):
        for a2 in agents[i + 1:]:
            f1, f2 = agent_forms[a1], agent_forms[a2]
            cells = min(len(f1), len(f2))
            d = (
                sum(1 for x, y in zip(f1[:cells], f2[:cells]) if x != y) / cells
                if cells > 0 else 0.0
            )
            sum_dists[a1] += d
            sum_dists[a2] += d

    return min(agents, key=lambda a: sum_dists[a])


def _compute_run_alphas(
    run_dir: Path,
) -> Tuple[float, float, float, float, float, int]:
    """Compute mean_alpha and centroid_alpha for one run.

    Returns (mean_alpha, std_alpha, mean_r_squared,
             centroid_alpha, centroid_r_squared, n_agents).
    """
    data = _load_final_tick_lexicons(run_dir)
    if data is None:
        nan = float("nan")
        return nan, nan, nan, nan, nan, 0

    alphas, r_squareds = [], []
    for agent_id, (counts, _forms) in data.items():
        alpha, r_sq, _nfit, _ntot = _fit_power_law_to_counts(counts)
        if not math.isnan(alpha):
            alphas.append(alpha)
            r_squareds.append(r_sq)

    centroid_id = _find_centroid({aid: forms for aid, (_c, forms) in data.items()})
    c_alpha, c_r_sq, _nfit, _ntot = _fit_power_law_to_counts(data[centroid_id][0])

    nan = float("nan")
    return (
        float(np.mean(alphas)) if alphas else nan,
        float(np.std(alphas, ddof=1)) if len(alphas) > 1 else nan,
        float(np.mean(r_squareds)) if r_squareds else nan,
        c_alpha,
        c_r_sq,
        len(alphas),
    )


def _find_run_dirs(run_dirs: Sequence[str], runs_glob: Optional[str]) -> List[Path]:
    paths = [Path(p) for p in run_dirs]
    if runs_glob:
        paths.extend(sorted(Path().glob(runs_glob)))
    seen: set = set()
    resolved: List[Path] = []
    for p in paths:
        p = p.resolve()
        if p not in seen:
            seen.add(p)
            resolved.append(p)
    return resolved


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6f}"
    return str(value)


def compute_power_law_per_run(run_dirs: List[Path]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for run_dir in run_dirs:
        family, condition, seed = _parse_path_parts(run_dir)
        mean_a, std_a, mean_r2, cent_a, cent_r2, n = _compute_run_alphas(run_dir)
        rows.append({
            "run_dir": str(run_dir),
            "family": family,
            "condition": condition,
            "seed": seed,
            "mean_alpha": mean_a,
            "std_alpha": std_a,
            "mean_r_squared": mean_r2,
            "centroid_alpha": cent_a,
            "centroid_r_squared": cent_r2,
            "n_agents": n,
        })
    return rows


def aggregate_by_family_condition(
    per_run: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(
        lambda: {"mean_alpha": [], "centroid_alpha": []}
    )
    for row in per_run:
        key = (str(row["family"]), str(row["condition"]))
        for col in ("mean_alpha", "centroid_alpha"):
            v = row[col]
            if isinstance(v, float) and not math.isnan(v):
                grouped[key][col].append(v)

    agg: List[Dict[str, object]] = []
    for (family, condition), buckets in sorted(grouped.items()):
        entry: Dict[str, object] = {"family": family, "condition": condition}
        for col in ("mean_alpha", "centroid_alpha"):
            vals = buckets[col]
            entry[f"n_runs_{col}"] = len(vals)
            entry[f"mean_{col}"] = float(np.mean(vals)) if vals else float("nan")
            entry[f"std_{col}"] = (
                float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
            )
        agg.append(entry)
    return agg


def _write_tsv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_fmt(row[c]) for c in columns])


def _print_tsv(rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    columns = list(rows[0].keys())
    print("\t".join(columns))
    for row in rows:
        print("\t".join(_fmt(row[c]) for c in columns))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit power law shape parameter to stem alternation distributions."
    )
    parser.add_argument("--run-dir", action="append", default=[])
    parser.add_argument("--runs-glob", help="e.g. 'data/paper_basic_behaviour_default/*/*/*'")
    parser.add_argument("--output", help="TSV for per-run results (default: stdout)")
    parser.add_argument("--aggregated-output", help="TSV for family/condition aggregated results")
    args = parser.parse_args()

    run_dirs = _find_run_dirs(args.run_dir, args.runs_glob)
    if not run_dirs:
        raise SystemExit("No run directories found.")

    per_run = compute_power_law_per_run(run_dirs)
    aggregated = aggregate_by_family_condition(per_run)

    if args.output:
        _write_tsv(Path(args.output), per_run)
        print(f"Per-run: {Path(args.output).resolve()}")
    else:
        _print_tsv(per_run)

    if args.aggregated_output:
        _write_tsv(Path(args.aggregated_output), aggregated)
        print(f"Aggregated: {Path(args.aggregated_output).resolve()}")
    else:
        print("\n--- Aggregated (family / condition) ---")
        _print_tsv(aggregated)


if __name__ == "__main__":
    main()
