"""Fit power law to stem alternation signature distributions.

A stem alternation distribution is intrinsic to each agent: for a given
agent's lexicon, each stem carries a signature (e.g. "000000", "000001")
describing which stem variant appears in each inflectional slot. The
frequency distribution of those signatures within the lexicon is what we
fit a power law to.

The script writes up to three tables over the same set of runs:

  - --output: per-run population summary, with two statistics for comparison:
      * agent_mean_power_law_alpha: average of per-agent alphas across all
        agents
      * centroid_power_law_alpha: alpha of the single centroid agent (minimum
        mean pairwise form-distance to all others)
  - --aggregated-output: per-(family, condition) means/stds of the population
    summary. This is the alpha column of the effect-size heatmap.
  - --representatives-output: per-run alphas for three representative agents,
    which figures/plot_power_law_alpha_aihl.py joins with the per-run AIHL
    scores for the alpha-vs-AIHL figure:
      * aihl    -- the representative agent the AIHL pipeline scores: the
                   per-component selection made by the AIHL lexicon extraction
                   (the last agent in key-sorted order within each component),
                   reproduced here deterministically.
      * medoid  -- the per-component Levenshtein medoid (the agent with the
                   minimal summed form distance to all other agents in its
                   component).
      * popmean -- mean of the per-agent alphas over all agents in the run (a
                   stable population-level reference, not a single agent).
    Multi-component runs (cascade_targeting, population_split/components_{2,3})
    yield one representative per component (one "dialect"); the run-level alpha
    for the aihl/medoid series is the unweighted mean of the per-component
    alphas, mirroring how AIHL scores each dialect representative.

Fitting model: probability(rank) ~ rank^{-alpha}, estimated by OLS on
log(probability) ~ -alpha * log(rank) + intercept over all ranked signature
types. This matches empirical_stem_allomorphy/src/commands/distribution_shape.py.

Examples:
  python -m exploratory_experiments.tables.power_law_stem_alternation \\
    --runs-glob 'data/simulations/family=*/condition=*/seed=*' \\
    --tick 2000 \\
    --output exploratory_experiments/results/tables/power_law_per_run.tsv \\
    --aggregated-output exploratory_experiments/results/tables/power_law_aggregated.tsv \\
    --representatives-output exploratory_experiments/results/tables/power_law_alpha_per_run.tsv

  # Sensitivity analysis excluding signature types that occur only once.
  python -m exploratory_experiments.tables.power_law_stem_alternation \\
    --runs-glob 'data/simulations/family=*/condition=*/seed=*' \\
    --tick 2000 \\
    --exclude-singleton-signatures \\
    --output exploratory_experiments/results/tables/power_law_no_singletons_per_run.tsv \\
    --aggregated-output exploratory_experiments/results/tables/power_law_no_singletons_aggregated.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from exploratory_experiments.tables.baseline_metadata import (
        is_baseline_condition,
        is_global_default_baseline_condition,
    )
except Exception:  # pragma: no cover - metadata is optional for the core math
    def is_baseline_condition(family: str, condition: str) -> bool:  # type: ignore
        return False

    def is_global_default_baseline_condition(family: str, condition: str) -> bool:  # type: ignore
        return False


_PATH_FAMILY_RE = re.compile(r"family=([^/\\]+)")
_PATH_CONDITION_RE = re.compile(r"condition=([^/\\]+)")
_PATH_SEED_RE = re.compile(r"seed=([^/\\]+)")
_LEXICON_FILE_RE = re.compile(r"agent_(?P<agent>\d+)_(?P<tick>\d+)_lexicon\.txt$")

# Lexicon .txt columns (see analysis/lexicon_splitter.py FIELDS).
_COL_SIGNATURE = 2
_COL_DIALECT = 7
_COL_COMPONENT = 8


def _parse_path_parts(path: Path) -> Tuple[str, str, str]:
    s = str(path)
    family = (m := _PATH_FAMILY_RE.search(s)) and m.group(1) or ""
    condition = (m := _PATH_CONDITION_RE.search(s)) and m.group(1) or ""
    seed = (m := _PATH_SEED_RE.search(s)) and m.group(1) or ""
    return family, condition, seed


def _fit_power_law_to_counts(
    counts: List[int],
    *,
    exclude_singletons: bool = False,
) -> Tuple[float, float, float, int]:
    """OLS power law on ranked signature probabilities.

    Returns (alpha, r_squared_log, rmse_log, n_types). The implementation mirrors
    empirical_stem_allomorphy's distribution-shape command: normalize counts to
    probabilities, sort descending, fit in log rank-probability space, then
    normalize fitted probabilities before computing log-RMSE/log-R^2.
    """
    min_count = 1 if exclude_singletons else 0
    counts_arr = np.asarray([count for count in counts if count > min_count], dtype=float)
    n_types = int(counts_arr.size)
    if n_types < 2:
        if exclude_singletons:
            nan = float("nan")
            return nan, nan, nan, n_types
        return 0.0, 0.0, 0.0, n_types

    probabilities = np.sort(counts_arr / float(counts_arr.sum()))[::-1]
    ranks = np.arange(1, n_types + 1, dtype=float)
    x = np.log(ranks)
    y = np.log(probabilities)
    slope, intercept = np.polyfit(x, y, 1)

    alpha = -float(slope)
    if not np.isfinite(alpha) or abs(alpha) < 1e-12:
        alpha = 0.0

    fitted = np.exp(intercept + slope * x)
    fitted = fitted / fitted.sum()
    fitted_log = np.log(fitted)
    rmse = float(np.sqrt(np.mean((y - fitted_log) ** 2)))
    ss_res = float(np.sum((y - fitted_log) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    if not np.isfinite(r_squared):
        r_squared = 0.0
    if not np.isfinite(rmse):
        rmse = 0.0
    return alpha, r_squared, rmse, n_types


# --- Population summary (per-run + per-condition aggregate) -------------------


def _load_tick_lexicons(
    run_dir: Path,
    *,
    tick: Optional[int] = None,
) -> Optional[Dict[int, Tuple[List[int], List[str]]]]:
    """Read all agents' lexicons at a fixed tick, or the final tick by default.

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

    selected_tick = max(ticks) if tick is None else tick
    if selected_tick not in ticks:
        return None

    result: Dict[int, Tuple[List[int], List[str]]] = {}
    for agent_id, f in sorted(ticks[selected_tick].items()):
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


def _compute_run_power_law(
    run_dir: Path,
    *,
    exclude_singletons: bool = False,
    tick: Optional[int] = None,
) -> Tuple[float, float, float, float, float, float, float, float, float, int]:
    """Compute population and centroid power-law summaries for one run.

    Returns (agent_mean_alpha, agent_std_alpha, agent_mean_r_squared,
             agent_mean_rmse_log, agent_mean_signature_types,
             centroid_alpha, centroid_r_squared, centroid_rmse_log,
             centroid_signature_types, n_agents).
    """
    data = _load_tick_lexicons(run_dir, tick=tick)
    if data is None:
        nan = float("nan")
        return nan, nan, nan, nan, nan, nan, nan, nan, nan, 0

    alphas, r_squareds, rmses, n_types = [], [], [], []
    for agent_id, (counts, _forms) in data.items():
        alpha, r_sq, rmse, n_type = _fit_power_law_to_counts(
            counts,
            exclude_singletons=exclude_singletons,
        )
        if not math.isfinite(alpha):
            continue
        alphas.append(alpha)
        r_squareds.append(r_sq)
        rmses.append(rmse)
        n_types.append(n_type)

    centroid_id = _find_centroid({aid: forms for aid, (_c, forms) in data.items()})
    c_alpha, c_r_sq, c_rmse, c_n_type = _fit_power_law_to_counts(
        data[centroid_id][0],
        exclude_singletons=exclude_singletons,
    )

    nan = float("nan")
    return (
        float(np.mean(alphas)) if alphas else nan,
        float(np.std(alphas, ddof=1)) if len(alphas) > 1 else nan,
        float(np.mean(r_squareds)) if r_squareds else nan,
        float(np.mean(rmses)) if rmses else nan,
        float(np.mean(n_types)) if n_types else nan,
        c_alpha,
        c_r_sq,
        c_rmse,
        float(c_n_type),
        len(alphas),
    )


def compute_power_law_per_run(
    run_dirs: List[Path],
    *,
    exclude_singletons: bool = False,
    tick: Optional[int] = None,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for run_dir in run_dirs:
        family, condition, seed = _parse_path_parts(run_dir)
        (
            agent_mean_alpha,
            agent_std_alpha,
            agent_mean_r2,
            agent_mean_rmse,
            agent_mean_n_types,
            centroid_alpha,
            centroid_r2,
            centroid_rmse,
            centroid_n_types,
            n_agents,
        ) = _compute_run_power_law(
            run_dir,
            exclude_singletons=exclude_singletons,
            tick=tick,
        )
        rows.append({
            "run_dir": str(run_dir),
            "family": family,
            "condition": condition,
            "seed": seed,
            "tick": "final" if tick is None else tick,
            "agent_mean_power_law_alpha": agent_mean_alpha,
            "agent_std_power_law_alpha": agent_std_alpha,
            "agent_mean_power_law_r2_log": agent_mean_r2,
            "agent_mean_power_law_rmse_log": agent_mean_rmse,
            "agent_mean_signature_types": agent_mean_n_types,
            "centroid_power_law_alpha": centroid_alpha,
            "centroid_power_law_r2_log": centroid_r2,
            "centroid_power_law_rmse_log": centroid_rmse,
            "centroid_signature_types": centroid_n_types,
            "n_agents": n_agents,
        })
    return rows


AGGREGATED_METRICS = (
    "agent_mean_power_law_alpha",
    "agent_mean_power_law_r2_log",
    "agent_mean_power_law_rmse_log",
    "agent_mean_signature_types",
    "centroid_power_law_alpha",
    "centroid_power_law_r2_log",
    "centroid_power_law_rmse_log",
    "centroid_signature_types",
)


def aggregate_by_family_condition(
    per_run: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(
        lambda: {metric: [] for metric in AGGREGATED_METRICS}
    )
    for row in per_run:
        key = (str(row["family"]), str(row["condition"]))
        for col in AGGREGATED_METRICS:
            v = row[col]
            if isinstance(v, float) and not math.isnan(v):
                grouped[key][col].append(v)

    agg: List[Dict[str, object]] = []
    for (family, condition), buckets in sorted(grouped.items()):
        entry: Dict[str, object] = {"family": family, "condition": condition}
        entry["n_runs"] = max((len(vals) for vals in buckets.values()), default=0)
        for col in AGGREGATED_METRICS:
            vals = buckets[col]
            entry[f"mean_{col}"] = float(np.mean(vals)) if vals else float("nan")
            entry[f"std_{col}"] = (
                float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
            )
        agg.append(entry)
    return agg


# --- Representative-agent alphas (aihl / medoid / popmean) ---------------------


def _component_differences():
    """Import analysis/component_differences with the sys.path it needs.

    component_differences uses bare imports (`from distance import ...`,
    `from lexicon_splitter import ...`) and `from core.forms.utils import ...`,
    so both the repo root and analysis/ must be importable. This mirrors the
    sys.path manipulation in AIHistoricalLinguist/tools/lexicons_to_jsonl.py.
    """
    repo_root = Path(__file__).resolve().parents[2]
    analysis_dir = repo_root / "analysis"
    for p in (str(repo_root), str(analysis_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import component_differences  # noqa: E402  (bare import via analysis/ on path)

    return component_differences


class AgentLexicon:
    """Tick signature distribution and identity for a single agent."""

    __slots__ = ("agent_id", "component", "dialect", "key", "counts")

    def __init__(self, agent_id: int, component: str, dialect: str, counts: List[int]):
        self.agent_id = agent_id
        self.component = component
        self.dialect = dialect
        # Full agent key as component_differences builds it, used to reproduce
        # the AIHL extraction's per-component representative selection.
        self.key = f"agent_{agent_id}/{dialect}/{component}"
        self.counts = counts  # signature counts, sorted descending


def _resolve_tick(lex_dir: Path, tick: Optional[int]) -> Optional[int]:
    ticks: set = set()
    for f in lex_dir.glob("agent_*_*_lexicon.txt"):
        m = _LEXICON_FILE_RE.match(f.name)
        if m:
            ticks.add(int(m.group("tick")))
    if not ticks:
        return None
    if tick is None:
        return max(ticks)
    return tick if tick in ticks else None


def _load_agents(run_dir: Path, tick: Optional[int]) -> Tuple[Dict[int, AgentLexicon], Optional[int]]:
    lex_dir = run_dir / "agent_stats" / "lexicons"
    if not lex_dir.exists():
        return {}, None
    selected = _resolve_tick(lex_dir, tick)
    if selected is None:
        return {}, None

    agents: Dict[int, AgentLexicon] = {}
    for f in lex_dir.glob(f"agent_*_{selected}_lexicon.txt"):
        m = _LEXICON_FILE_RE.match(f.name)
        if not m:
            continue
        agent_id = int(m.group("agent"))
        sig: Counter = Counter()
        component: Optional[str] = None
        dialect: Optional[str] = None
        with f.open("r") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= _COL_SIGNATURE:
                    continue
                sig[parts[_COL_SIGNATURE]] += 1
                if component is None and len(parts) > _COL_COMPONENT:
                    component = parts[_COL_COMPONENT]
                    dialect = parts[_COL_DIALECT]
        if not sig:
            continue
        agents[agent_id] = AgentLexicon(
            agent_id=agent_id,
            component=component if component is not None else "0",
            dialect=dialect if dialect is not None else "-1",
            counts=sorted(sig.values(), reverse=True),
        )
    return agents, selected


def _aihl_scored_agents(agents: Dict[int, AgentLexicon]) -> List[int]:
    """The representative the AIHL extraction selects per component.

    component_differences.find_centroids returns the final loop index over the
    agents sorted ascending by key, i.e. the last agent in key-sorted order
    within each component; this reproduces that selection deterministically.
    """
    by_comp: Dict[str, List[int]] = defaultdict(list)
    for aid, a in agents.items():
        by_comp[a.component].append(aid)
    chosen: List[int] = []
    for comp, aids in sorted(by_comp.items()):
        chosen.append(max(aids, key=lambda aid: agents[aid].key))
    return chosen


def _medoid_agents(run_dir: Path, tick: int, agents: Dict[int, AgentLexicon]) -> List[int]:
    """The per-component Levenshtein medoid.

    Computed directly from the pairwise distance matrices: the agent with the
    minimal summed form distance to all other agents in its component.
    """
    cd = _component_differences()
    path_glob = f"{run_dir}/agent_stats/lexicons/*_{tick}_lexicon.txt"
    comp_lex = cd.get_component_lexicons(path_glob)
    comp_dist = cd.build_distance_matrices(comp_lex)
    chosen: List[int] = []
    for comp, (distances, agent_keys) in comp_dist.items():
        sums = distances.sum(axis=1)  # diagonal is zero, so self-distance is moot
        idx = int(np.argmin(sums))
        aid = int(agent_keys[idx].split("/")[0].split("_")[1])
        if aid in agents:
            chosen.append(aid)
    return chosen


def _alpha_over_agents(
    agent_ids: Sequence[int],
    agents: Dict[int, AgentLexicon],
    *,
    exclude_singletons: bool,
) -> Tuple[float, float, float]:
    """Mean (alpha, r2_log, n_types) over the given agents' signature fits."""
    alphas, r2s, n_types = [], [], []
    for aid in agent_ids:
        counts = agents[aid].counts
        alpha, r2, _rmse, n_type = _fit_power_law_to_counts(
            counts, exclude_singletons=exclude_singletons
        )
        if not math.isfinite(alpha):
            continue
        alphas.append(alpha)
        r2s.append(r2)
        n_types.append(n_type)
    nan = float("nan")
    if not alphas:
        return nan, nan, nan
    return float(np.mean(alphas)), float(np.mean(r2s)), float(np.mean(n_types))


def _compute_representatives_run(
    run_dir: Path,
    *,
    tick: Optional[int],
    exclude_singletons: bool,
) -> Optional[Dict[str, object]]:
    agents, resolved_tick = _load_agents(run_dir, tick)
    if not agents or resolved_tick is None:
        return None

    family, condition, seed = _parse_path_parts(run_dir)
    n_components = len({a.component for a in agents.values()})

    aihl_ids = _aihl_scored_agents(agents)
    try:
        medoid_ids = _medoid_agents(run_dir, resolved_tick, agents)
    except Exception as exc:  # keep going; record the failure
        print(f"  ! medoid failed for {run_dir}: {exc}", file=sys.stderr)
        medoid_ids = []

    aihl_alpha, aihl_r2, aihl_nt = _alpha_over_agents(
        aihl_ids, agents, exclude_singletons=exclude_singletons
    )
    medoid_alpha, medoid_r2, medoid_nt = _alpha_over_agents(
        medoid_ids, agents, exclude_singletons=exclude_singletons
    )

    pop_alphas, pop_r2s, pop_nt = [], [], []
    for a in agents.values():
        alpha, r2, _rmse, n_type = _fit_power_law_to_counts(
            a.counts, exclude_singletons=exclude_singletons
        )
        if math.isfinite(alpha):
            pop_alphas.append(alpha)
            pop_r2s.append(r2)
            pop_nt.append(n_type)
    nan = float("nan")
    popmean_alpha = float(np.mean(pop_alphas)) if pop_alphas else nan
    popmean_std = float(np.std(pop_alphas, ddof=1)) if len(pop_alphas) > 1 else nan
    popmean_r2 = float(np.mean(pop_r2s)) if pop_r2s else nan
    popmean_nt = float(np.mean(pop_nt)) if pop_nt else nan

    return {
        "run_dir": str(run_dir),
        "family": family,
        "condition": condition,
        "seed": seed,
        "tick": resolved_tick,
        "n_agents": len(agents),
        "n_components": n_components,
        "aihl_alpha": aihl_alpha,
        "aihl_r2_log": aihl_r2,
        "aihl_signature_types": aihl_nt,
        "aihl_agents": ";".join(str(a) for a in sorted(aihl_ids)),
        "medoid_alpha": medoid_alpha,
        "medoid_r2_log": medoid_r2,
        "medoid_signature_types": medoid_nt,
        "medoid_agents": ";".join(str(a) for a in sorted(medoid_ids)),
        "popmean_alpha": popmean_alpha,
        "popmean_alpha_std": popmean_std,
        "popmean_r2_log": popmean_r2,
        "popmean_signature_types": popmean_nt,
        "is_family_baseline": int(bool(is_baseline_condition(family, condition))),
        "is_global_default": int(bool(is_global_default_baseline_condition(family, condition))),
    }


def compute_representatives_per_run(
    run_dirs: List[Path],
    *,
    tick: Optional[int],
    exclude_singletons: bool,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for i, run_dir in enumerate(run_dirs, 1):
        row = _compute_representatives_run(
            run_dir, tick=tick, exclude_singletons=exclude_singletons
        )
        if row is not None:
            rows.append(row)
        if i % 25 == 0 or i == len(run_dirs):
            print(f"  processed {i}/{len(run_dirs)} runs", file=sys.stderr)
    return rows


# --- CLI -----------------------------------------------------------------------


def _find_run_dirs(run_dirs: Sequence[str], runs_globs: Optional[Sequence[str]]) -> List[Path]:
    paths = [Path(p) for p in run_dirs]
    for pattern in runs_globs or []:
        paths.extend(sorted(p for p in Path().glob(pattern) if p.is_dir()))
    seen: set = set()
    resolved: List[Path] = []
    for p in paths:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            resolved.append(p)
    return resolved


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6f}"
    return str(value)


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
    parser.add_argument(
        "--runs-glob",
        action="append",
        default=[],
        help="e.g. 'data/simulations/family=*/condition=*/seed=*'. May be passed multiple times.",
    )
    parser.add_argument("--output", help="TSV for per-run results (default: stdout)")
    parser.add_argument("--aggregated-output", help="TSV for family/condition aggregated results")
    parser.add_argument(
        "--representatives-output",
        help=(
            "TSV of per-run alphas for the aihl/medoid/popmean representative "
            "agents (input to the alpha-vs-AIHL figure)."
        ),
    )
    parser.add_argument(
        "--exclude-singleton-signatures",
        action="store_true",
        help="Exclude signature types with count == 1 before fitting.",
    )
    parser.add_argument(
        "--tick",
        type=int,
        default=None,
        help="Lexicon tick to use for every run. Defaults to each run's final tick.",
    )
    args = parser.parse_args()

    run_dirs = _find_run_dirs(args.run_dir, args.runs_glob)
    if not run_dirs:
        raise SystemExit("No run directories found.")

    per_run = compute_power_law_per_run(
        run_dirs,
        exclude_singletons=args.exclude_singleton_signatures,
        tick=args.tick,
    )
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

    if args.representatives_output:
        representatives = compute_representatives_per_run(
            run_dirs,
            tick=args.tick,
            exclude_singletons=args.exclude_singleton_signatures,
        )
        _write_tsv(Path(args.representatives_output), representatives)
        print(
            f"Representatives: {Path(args.representatives_output).resolve()}"
            f"  ({len(representatives)} rows)"
        )


if __name__ == "__main__":
    main()
