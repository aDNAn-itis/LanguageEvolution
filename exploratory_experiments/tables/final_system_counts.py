"""Count final stem-alternation, suppletion, signature, and paradigm richness.

This is a post-hoc helper for saved simulator lexicon snapshots.  It keeps two
lexeme-level notions separate:

* stem-alternating lexemes have more than one distinct stem index in their
  stem-alternation signature, e.g. ``000110``;
* distance-defined suppletive lexemes have distinct realized stem alternants
  whose maximum normalized edit distance meets a chosen threshold.

The distance criterion is meant to separate cases like English go/went from
small phonological alternations.  Paradigm counts are based on the serialized
affix-pattern field, not the local ``Paradigm N`` label.

Example:
  python -m exploratory_experiments.tables.final_system_counts \
    --run-root data/simulations \
    --tick 2000 \
    --output-dir exploratory_experiments/results/tables/final_system_counts
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


_PATH_FAMILY_RE = re.compile(r"family=([^/\\]+)")
_PATH_CONDITION_RE = re.compile(r"condition=([^/\\]+)")
_PATH_SEED_RE = re.compile(r"seed=([^/\\]+)")
_LEXICON_FILE_RE = re.compile(r"agent_(?P<agent>\d+)_(?P<tick>\d+)_lexicon\.txt$")


@dataclass(frozen=True)
class LexiconCounts:
    num_lexemes: int
    stem_alternating_lexemes: int
    stem_alternating_lexeme_proportion: float
    signature_types: int
    stem_alternating_signature_types: int
    paradigm_types: int
    mean_signature_slot_complexity: float
    mean_max_stem_edit_distance: float
    mean_max_stem_edit_distance_alternating: float
    distant_lexemes_by_threshold: Tuple[Tuple[float, int], ...]
    signatures: frozenset[str]
    paradigms: frozenset[str]


def _parse_path_parts(path: Path) -> Tuple[str, str, str]:
    raw = str(path)
    family = (m := _PATH_FAMILY_RE.search(raw)) and m.group(1) or ""
    condition = (m := _PATH_CONDITION_RE.search(raw)) and m.group(1) or ""
    seed = (m := _PATH_SEED_RE.search(raw)) and m.group(1) or ""
    return family, condition, seed


def _dataset_name(root: Path) -> str:
    return root.name


def _find_run_dirs(roots: Sequence[Path]) -> List[Tuple[str, Path]]:
    run_dirs: List[Tuple[str, Path]] = []
    for root in roots:
        dataset = _dataset_name(root)
        for run_dir in sorted(root.glob("family=*/condition=*/seed=*")):
            if (run_dir / "agent_stats" / "lexicons").exists():
                run_dirs.append((dataset, run_dir))
    return run_dirs


def _lexicon_paths_at_tick(run_dir: Path, tick: int) -> Dict[int, Path]:
    lexicon_dir = run_dir / "agent_stats" / "lexicons"
    paths: Dict[int, Path] = {}
    for path in lexicon_dir.glob(f"agent_*_{tick}_lexicon.txt"):
        match = _LEXICON_FILE_RE.match(path.name)
        if not match:
            continue
        agent_id = int(match.group("agent"))
        paths[agent_id] = path
    return dict(sorted(paths.items()))


def _available_ticks(run_dir: Path) -> List[int]:
    lexicon_dir = run_dir / "agent_stats" / "lexicons"
    ticks = set()
    for path in lexicon_dir.glob("agent_*_*_lexicon.txt"):
        match = _LEXICON_FILE_RE.match(path.name)
        if match:
            ticks.add(int(match.group("tick")))
    return sorted(ticks)


def _signature_complexity(signature: str) -> int:
    return len(set(signature)) if signature else 0


def _threshold_tag(threshold: float) -> str:
    return f"t_{threshold:g}".replace(".", "_").replace("-", "minus_")


def _parse_thresholds(raw: str) -> List[float]:
    thresholds = sorted({float(part.strip()) for part in raw.split(",") if part.strip()})
    if not thresholds:
        raise ValueError("At least one distance threshold is required.")
    for threshold in thresholds:
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError(f"Distance threshold must be in [0, 1]: {threshold}")
    return thresholds


def _deaccent(value: str) -> str:
    return value.replace("'", "").replace('"', "")


def _stem_from_form(form: str) -> str:
    stem = form.split("+", 1)[0]
    return _deaccent(stem)


def _unique_preserve_order(values: Sequence[str]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _normalized_edit_distance(left: str, right: str) -> float:
    denom = max(len(left), len(right), 1)
    return _levenshtein(left, right) / float(denom)


def _max_pairwise_normalized_edit_distance(values: Sequence[str]) -> float:
    if len(values) < 2:
        return 0.0
    max_distance = 0.0
    for i, left in enumerate(values):
        for right in values[i + 1 :]:
            max_distance = max(max_distance, _normalized_edit_distance(left, right))
    return max_distance


def _summarize_lexicon(path: Path, thresholds: Sequence[float]) -> LexiconCounts:
    signatures: List[str] = []
    paradigms: List[str] = []
    max_stem_distances: List[float] = []
    max_stem_distances_alternating: List[float] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            signature = parts[2]
            signatures.append(signature)
            paradigms.append(parts[4])
            stems = _unique_preserve_order(
                [_stem_from_form(form) for form in parts[6].split()]
            )
            max_distance = _max_pairwise_normalized_edit_distance(stems)
            max_stem_distances.append(max_distance)
            if _signature_complexity(signature) > 1:
                max_stem_distances_alternating.append(max_distance)

    num_lexemes = len(signatures)
    stem_alternating_lexemes = sum(
        1 for signature in signatures if _signature_complexity(signature) > 1
    )
    distinct_signatures = frozenset(signatures)
    distinct_paradigms = frozenset(paradigms)
    distinct_alternating_signatures = frozenset(
        signature for signature in distinct_signatures if _signature_complexity(signature) > 1
    )
    mean_complexity = (
        statistics.fmean(_signature_complexity(signature) for signature in signatures)
        if signatures
        else float("nan")
    )
    mean_distance = (
        statistics.fmean(max_stem_distances)
        if max_stem_distances
        else float("nan")
    )
    mean_alternating_distance = (
        statistics.fmean(max_stem_distances_alternating)
        if max_stem_distances_alternating
        else float("nan")
    )
    distant_counts = tuple(
        (
            threshold,
            sum(
                1
                for distance in max_stem_distances_alternating
                if distance >= threshold
            ),
        )
        for threshold in thresholds
    )

    return LexiconCounts(
        num_lexemes=num_lexemes,
        stem_alternating_lexemes=stem_alternating_lexemes,
        stem_alternating_lexeme_proportion=(
            stem_alternating_lexemes / num_lexemes if num_lexemes else float("nan")
        ),
        signature_types=len(distinct_signatures),
        stem_alternating_signature_types=len(distinct_alternating_signatures),
        paradigm_types=len(distinct_paradigms),
        mean_signature_slot_complexity=mean_complexity,
        mean_max_stem_edit_distance=mean_distance,
        mean_max_stem_edit_distance_alternating=mean_alternating_distance,
        distant_lexemes_by_threshold=distant_counts,
        signatures=distinct_signatures,
        paradigms=distinct_paradigms,
    )


def _mean(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if not math.isnan(float(value))]
    return statistics.fmean(vals) if vals else float("nan")


def _sd(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if not math.isnan(float(value))]
    return statistics.stdev(vals) if len(vals) > 1 else float("nan")


def _min(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if not math.isnan(float(value))]
    return min(vals) if vals else float("nan")


def _max(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if not math.isnan(float(value))]
    return max(vals) if vals else float("nan")


def _summarize_numeric(prefix: str, values: Sequence[float]) -> Dict[str, float]:
    return {
        f"{prefix}_mean": _mean(values),
        f"{prefix}_sd": _sd(values),
        f"{prefix}_min": _min(values),
        f"{prefix}_max": _max(values),
    }


def summarize_run(
    *,
    dataset: str,
    run_dir: Path,
    tick: int,
    strict_tick: bool,
    distance_thresholds: Sequence[float],
) -> Dict[str, object]:
    family, condition, seed = _parse_path_parts(run_dir)
    lexicon_paths = _lexicon_paths_at_tick(run_dir, tick)
    if not lexicon_paths:
        message = (
            f"No lexicon snapshots at tick {tick} under "
            f"{run_dir / 'agent_stats' / 'lexicons'}"
        )
        if strict_tick:
            raise FileNotFoundError(message)
        return {
            "dataset": dataset,
            "family": family,
            "condition": condition,
            "seed": seed,
            "run_dir": str(run_dir),
            "tick": tick,
            "status": "missing_tick",
            "available_ticks": ",".join(str(t) for t in _available_ticks(run_dir)),
        }

    by_agent = {
        agent_id: _summarize_lexicon(path, distance_thresholds)
        for agent_id, path in lexicon_paths.items()
    }
    counts = list(by_agent.values())
    population_signatures = frozenset().union(*(count.signatures for count in counts))
    population_paradigms = frozenset().union(*(count.paradigms for count in counts))
    population_alternating_signatures = frozenset(
        signature
        for signature in population_signatures
        if _signature_complexity(signature) > 1
    )

    row: Dict[str, object] = {
        "dataset": dataset,
        "family": family,
        "condition": condition,
        "seed": seed,
        "run_dir": str(run_dir),
        "tick": tick,
        "status": "ok",
        "num_agents": len(counts),
        "num_lexemes_per_agent": _mean(count.num_lexemes for count in counts),
        "population_signature_types": len(population_signatures),
        "population_stem_alternating_signature_types": len(population_alternating_signatures),
        "population_paradigm_types": len(population_paradigms),
    }
    row.update(
        _summarize_numeric(
            "agent_stem_alternating_lexemes",
            [count.stem_alternating_lexemes for count in counts],
        )
    )
    row.update(
        _summarize_numeric(
            "agent_stem_alternating_lexeme_proportion",
            [count.stem_alternating_lexeme_proportion for count in counts],
        )
    )
    row.update(
        _summarize_numeric(
            "agent_signature_types",
            [count.signature_types for count in counts],
        )
    )
    row.update(
        _summarize_numeric(
            "agent_stem_alternating_signature_types",
            [count.stem_alternating_signature_types for count in counts],
        )
    )
    row.update(
        _summarize_numeric(
            "agent_paradigm_types",
            [count.paradigm_types for count in counts],
        )
    )
    row.update(
        _summarize_numeric(
            "agent_signature_slot_complexity",
            [count.mean_signature_slot_complexity for count in counts],
        )
    )
    row.update(
        _summarize_numeric(
            "agent_mean_max_stem_edit_distance",
            [count.mean_max_stem_edit_distance for count in counts],
        )
    )
    row.update(
        _summarize_numeric(
            "agent_mean_max_stem_edit_distance_alternating",
            [count.mean_max_stem_edit_distance_alternating for count in counts],
        )
    )
    for threshold in distance_thresholds:
        tag = _threshold_tag(threshold)
        by_threshold = [
            dict(count.distant_lexemes_by_threshold)[threshold] for count in counts
        ]
        row[f"suppletion_distance_threshold_{tag}"] = threshold
        row.update(
            _summarize_numeric(
                f"agent_distant_stem_alternation_lexemes_{tag}",
                by_threshold,
            )
        )
        row.update(
            _summarize_numeric(
                f"agent_distant_stem_alternation_lexeme_proportion_{tag}",
                [
                    value / count.num_lexemes if count.num_lexemes else float("nan")
                    for value, count in zip(by_threshold, counts)
                ],
            )
        )
    return row


def aggregate_rows(
    rows: Sequence[Mapping[str, object]],
    distance_thresholds: Sequence[float],
) -> List[Dict[str, object]]:
    numeric_columns = [
        "num_agents",
        "num_lexemes_per_agent",
        "agent_stem_alternating_lexemes_mean",
        "agent_stem_alternating_lexemes_sd",
        "agent_stem_alternating_lexeme_proportion_mean",
        "agent_signature_types_mean",
        "agent_signature_types_sd",
        "agent_stem_alternating_signature_types_mean",
        "agent_paradigm_types_mean",
        "agent_paradigm_types_sd",
        "agent_signature_slot_complexity_mean",
        "agent_mean_max_stem_edit_distance_mean",
        "agent_mean_max_stem_edit_distance_alternating_mean",
        "population_signature_types",
        "population_stem_alternating_signature_types",
        "population_paradigm_types",
    ]
    for threshold in distance_thresholds:
        tag = _threshold_tag(threshold)
        numeric_columns.extend(
            [
                f"agent_distant_stem_alternation_lexemes_{tag}_mean",
                f"agent_distant_stem_alternation_lexemes_{tag}_sd",
                f"agent_distant_stem_alternation_lexeme_proportion_{tag}_mean",
            ]
        )
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        grouped[(str(row["dataset"]), str(row["family"]), str(row["condition"]))].append(row)

    out: List[Dict[str, object]] = []
    for (dataset, family, condition), group in sorted(grouped.items()):
        summary: Dict[str, object] = {
            "dataset": dataset,
            "family": family,
            "condition": condition,
            "n_runs": len(group),
            "tick": ",".join(sorted({str(row["tick"]) for row in group})),
            "seeds": ",".join(sorted(str(row["seed"]) for row in group)),
        }
        for column in numeric_columns:
            values = [float(row[column]) for row in group if column in row]
            summary[f"mean_{column}"] = _mean(values)
            summary[f"sd_{column}"] = _sd(values)
        out.append(summary)
    return out


def compact_aggregate_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    primary_distance_threshold: float,
) -> List[Dict[str, object]]:
    tag = _threshold_tag(primary_distance_threshold)
    compact: List[Dict[str, object]] = []
    for row in rows:
        mean_suppletive = float(
            row[f"mean_agent_distant_stem_alternation_lexemes_{tag}_mean"]
        )
        mean_prop = float(
            row[f"mean_agent_distant_stem_alternation_lexeme_proportion_{tag}_mean"]
        )
        mean_alternating_prop = float(
            row["mean_agent_stem_alternating_lexeme_proportion_mean"]
        )
        compact.append(
            {
                "dataset": row["dataset"],
                "family": row["family"],
                "condition": row["condition"],
                "n_runs": row["n_runs"],
                "tick": row["tick"],
                "suppletion_distance_threshold": primary_distance_threshold,
                "mean_suppletive_lexemes_per_agent": mean_suppletive,
                "sd_suppletive_lexemes_per_agent": row[
                    f"sd_agent_distant_stem_alternation_lexemes_{tag}_mean"
                ],
                "mean_suppletive_lexeme_percent_per_agent": (
                    mean_prop * 100.0 if not math.isnan(mean_prop) else float("nan")
                ),
                "mean_stem_alternating_lexemes_per_agent": row[
                    "mean_agent_stem_alternating_lexemes_mean"
                ],
                "sd_stem_alternating_lexemes_per_agent": row[
                    "sd_agent_stem_alternating_lexemes_mean"
                ],
                "mean_stem_alternating_lexeme_percent_per_agent": (
                    mean_alternating_prop * 100.0
                    if not math.isnan(mean_alternating_prop)
                    else float("nan")
                ),
                "mean_max_stem_edit_distance_alternating": row[
                    "mean_agent_mean_max_stem_edit_distance_alternating_mean"
                ],
                "mean_signature_types_per_agent": row["mean_agent_signature_types_mean"],
                "sd_signature_types_per_agent": row["sd_agent_signature_types_mean"],
                "mean_paradigm_types_per_agent": row["mean_agent_paradigm_types_mean"],
                "sd_paradigm_types_per_agent": row["sd_agent_paradigm_types_mean"],
                "mean_population_signature_types": row["mean_population_signature_types"],
                "sd_population_signature_types": row["sd_population_signature_types"],
                "mean_population_paradigm_types": row["mean_population_paradigm_types"],
                "sd_population_paradigm_types": row["sd_population_paradigm_types"],
            }
        )
    return compact


def _format_value(value: object) -> str:
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6f}"
    return str(value)


def _write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "dataset",
        "family",
        "condition",
        "component_id",
        "seed",
        "n_runs",
        "tick",
        "seeds",
        "status",
        "num_agents",
        "num_lexemes_per_agent",
        "suppletion_distance_threshold",
        "mean_suppletive_lexemes_per_agent",
        "sd_suppletive_lexemes_per_agent",
        "mean_suppletive_lexeme_percent_per_agent",
        "mean_stem_alternating_lexemes_per_agent",
        "sd_stem_alternating_lexemes_per_agent",
        "mean_stem_alternating_lexeme_percent_per_agent",
        "mean_max_stem_edit_distance_alternating",
        "mean_signature_types_per_agent",
        "sd_signature_types_per_agent",
        "mean_paradigm_types_per_agent",
        "sd_paradigm_types_per_agent",
        "component_signature_types_mean",
        "component_signature_types_sd",
        "component_paradigm_types_mean",
        "component_paradigm_types_sd",
        "mean_population_signature_types",
        "sd_population_signature_types",
        "mean_population_paradigm_types",
        "sd_population_paradigm_types",
        "run_dir",
    ]
    ordered = [column for column in preferred if column in columns]
    ordered.extend(column for column in columns if column not in ordered)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=ordered,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _format_value(row.get(column, "")) for column in ordered})


_POPULATION_SPLIT_CONDITION_LABELS = {
    "components_1": "1 component",
    "components_2": "2 components",
    "components_3": "3 components",
}


def _component_id(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 9 and parts[8] != "":
                return int(parts[8])
    return 0


def _summarize_component(values: Sequence[float]) -> Dict[str, float]:
    return {"mean": _mean(values), "sd": _sd(values)}


def summarize_population_split_component_runs(
    *,
    run_root: Path,
    tick: int,
    distance_thresholds: Sequence[float],
    primary_distance_threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    run_dirs = sorted(run_root.glob("family=population_split/condition=*/seed=*"))
    for run_dir in run_dirs:
        family, condition, seed = _parse_path_parts(run_dir)
        lexicon_paths = _lexicon_paths_at_tick(run_dir, tick)
        by_component: Dict[int, List[Tuple[int, LexiconCounts]]] = defaultdict(list)
        for agent_id, path in lexicon_paths.items():
            counts = _summarize_lexicon(path, distance_thresholds)
            by_component[_component_id(path)].append((agent_id, counts))

        for component_id, agent_counts in sorted(by_component.items()):
            counts = [counts for _agent_id, counts in agent_counts]
            component_signatures = frozenset().union(*(count.signatures for count in counts))
            component_paradigms = frozenset().union(*(count.paradigms for count in counts))
            component_alternating_signatures = frozenset(
                signature
                for signature in component_signatures
                if _signature_complexity(signature) > 1
            )
            suppletive = [
                dict(count.distant_lexemes_by_threshold)[primary_distance_threshold]
                for count in counts
            ]
            rows.append(
                {
                    "family": family,
                    "condition": condition,
                    "seed": seed,
                    "tick": tick,
                    "component_id": component_id,
                    "run_dir": str(run_dir),
                    "num_agents": len(agent_counts),
                    "agent_suppletive_lexemes_mean": _mean(suppletive),
                    "agent_suppletive_lexemes_sd": _sd(suppletive),
                    "agent_signature_types_mean": _mean(
                        count.signature_types for count in counts
                    ),
                    "agent_signature_types_sd": _sd(
                        count.signature_types for count in counts
                    ),
                    "agent_paradigm_types_mean": _mean(
                        count.paradigm_types for count in counts
                    ),
                    "agent_paradigm_types_sd": _sd(
                        count.paradigm_types for count in counts
                    ),
                    "component_signature_types": len(component_signatures),
                    "component_stem_alternating_signature_types": len(
                        component_alternating_signatures
                    ),
                    "component_paradigm_types": len(component_paradigms),
                    "suppletion_distance_threshold": primary_distance_threshold,
                }
            )
    return rows


def aggregate_population_split_components(
    rows: Sequence[Mapping[str, object]]
) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, int], List[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["condition"]), int(row["component_id"]))].append(row)

    out: List[Dict[str, object]] = []
    for (condition, component_id), group in sorted(grouped.items()):
        row: Dict[str, object] = {
            "family": "population_split",
            "condition": condition,
            "component_id": component_id,
            "n_runs": len(group),
            "tick": ",".join(sorted({str(item["tick"]) for item in group})),
            "seeds": ",".join(sorted(str(item["seed"]) for item in group)),
        }
        for source, prefix in [
            ("num_agents", "num_agents"),
            ("agent_suppletive_lexemes_mean", "agent_suppletive_lexemes"),
            ("agent_signature_types_mean", "agent_signature_types"),
            ("agent_paradigm_types_mean", "agent_paradigm_types"),
            ("component_signature_types", "component_signature_types"),
            ("component_paradigm_types", "component_paradigm_types"),
        ]:
            values = [float(item[source]) for item in group]
            summary = _summarize_component(values)
            row[f"{prefix}_mean"] = summary["mean"]
            row[f"{prefix}_sd"] = summary["sd"]
        out.append(row)
    return out


def _component_condition_label(condition: str) -> str:
    return _POPULATION_SPLIT_CONDITION_LABELS.get(condition, condition.replace("_", " "))


def _plot_population_split_component_counts(
    rows: Sequence[Mapping[str, object]], output_prefix: Path
) -> None:
    if not rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(rows, key=lambda row: (str(row["condition"]), int(row["component_id"])))
    labels = [
        f"{_component_condition_label(str(row['condition']))}: "
        f"component {int(row['component_id'])}"
        for row in ordered
    ]
    panels = [
        (
            "agent_suppletive_lexemes_mean",
            "agent_suppletive_lexemes_sd",
            "Suppletive lexemes",
        ),
        ("agent_signature_types_mean", "agent_signature_types_sd", "Signatures"),
        ("agent_paradigm_types_mean", "agent_paradigm_types_sd", "Paradigms"),
    ]
    y_positions = list(range(len(ordered)))[::-1]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.5, max(3.8, 0.38 * len(ordered) + 1.2)),
        sharey=True,
    )
    colors = ["#5AA469", "#4C78A8", "#F58518"]
    for ax, (mean_col, sd_col, title), color in zip(axes, panels, colors):
        means = [float(row[mean_col]) for row in ordered]
        sds = [
            float(row[sd_col]) if str(row.get(sd_col, "")) != "nan" else 0.0
            for row in ordered
        ]
        ax.errorbar(
            means,
            y_positions,
            xerr=sds,
            fmt="none",
            ecolor="#555555",
            elinewidth=0.9,
            capsize=2.2,
            zorder=1,
        )
        ax.scatter(
            means,
            y_positions,
            s=34,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=2,
        )
        ax.set_title(title)
        ax.grid(axis="x", color="#dddddd", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(labels, fontsize=9)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    fig.tight_layout()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300)
    fig.savefig(output_prefix.with_suffix(".pdf"))
    plt.close(fig)


def _population_split_component_table(rows: Sequence[Mapping[str, object]]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\small",
        "\\centering",
        "\\begin{tabular}{llrrrrrr}",
        "\\hline",
        "Condition & Component & Agents & Supp. & Sig. & Parad. & Comp. sig. & Comp. parad. \\\\",
        "\\hline",
    ]
    for row in sorted(rows, key=lambda item: (str(item["condition"]), int(item["component_id"]))):
        condition = _component_condition_label(str(row["condition"]))
        component = f"{int(row['component_id'])}"
        lines.append(
            (
                f"{condition} & {component} & "
                f"{float(row['num_agents_mean']):.1f} & "
                f"{float(row['agent_suppletive_lexemes_mean']):.1f} & "
                f"{float(row['agent_signature_types_mean']):.1f} & "
                f"{float(row['agent_paradigm_types_mean']):.1f} & "
                f"{float(row['component_signature_types_mean']):.1f} & "
                f"{float(row['component_paradigm_types_mean']):.1f} \\\\"
            )
        )
    lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            (
                "\\caption{\\label{tab:population_split_component_counts} "
                "Component-level final-system counts for population-split runs. "
                "Supp., Sig., and Parad. are per-agent component means for "
                "distance-defined suppletive lexemes, stem-alternation signatures, "
                "and paradigms. Comp. sig. and Comp. parad. are union counts within "
                "the component. Values are averaged over simulation seeds.}"
            ),
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _write_population_split_component_readme(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Population split component counts",
                "",
                "Generated by `python -m exploratory_experiments.tables.final_system_counts`",
                "with `--population-split-component-output-dir`.",
                "",
                "The table and plot summarize final-system counts inside each disconnected",
                "population component, rather than over the whole split population.",
                "",
                "Files:",
                "",
                "- `population_split_component_counts_per_component.tsv`: one row per seed/component.",
                "- `population_split_component_counts_by_component.tsv`: means over seeds for each condition/component id.",
                "- `population_split_component_counts_table.tex`: companion LaTeX table.",
                "- `population_split_component_counts.{png,pdf}`: component-level count plot.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_population_split_component_outputs(
    *,
    run_root: Path,
    tick: int,
    distance_thresholds: Sequence[float],
    primary_distance_threshold: float,
    output_dir: Path,
) -> List[Path]:
    per_component = summarize_population_split_component_runs(
        run_root=run_root,
        tick=tick,
        distance_thresholds=distance_thresholds,
        primary_distance_threshold=primary_distance_threshold,
    )
    aggregate = aggregate_population_split_components(per_component)

    per_component_path = output_dir / "population_split_component_counts_per_component.tsv"
    aggregate_path = output_dir / "population_split_component_counts_by_component.tsv"
    table_path = output_dir / "population_split_component_counts_table.tex"
    plot_prefix = output_dir / "population_split_component_counts"
    _write_tsv(per_component_path, per_component)
    _write_tsv(aggregate_path, aggregate)
    table_path.write_text(_population_split_component_table(aggregate), encoding="utf-8")
    _plot_population_split_component_counts(aggregate, plot_prefix)
    _write_population_split_component_readme(output_dir / "README.md")
    return [
        per_component_path,
        aggregate_path,
        table_path,
        plot_prefix.with_suffix(".png"),
        plot_prefix.with_suffix(".pdf"),
    ]


def _write_readme(
    path: Path,
    *,
    tick: int,
    per_run_name: str,
    aggregate_name: str,
    compact_name: str,
) -> None:
    path.write_text(
        "\n".join(
            [
                "# Final system counts",
                "",
                "Generated by `python -m exploratory_experiments.tables.final_system_counts`.",
                "",
                f"All counts use lexicon snapshots at tick `{tick}`.",
                "",
                "Definitions:",
                "",
                "- `agent_stem_alternating_lexemes_*`: per-agent count of lexemes whose "
                "stem-alternation signature has more than one distinct stem index.",
                "- `agent_distant_stem_alternation_lexemes_t_*`: per-agent count "
                "of stem-alternating lexemes whose maximum normalized edit "
                "distance among realized stem alternants meets the threshold.",
                "- `mean_suppletive_lexemes_per_agent` in the compact table uses "
                "the primary distance threshold.",
                "- `agent_signature_types_*`: per-agent number of distinct "
                "stem-alternation signatures.",
                "- `agent_paradigm_types_*`: per-agent number of distinct serialized "
                "affix patterns. This uses the affix-pattern field, not the local "
                "`Paradigm N` label.",
                "- `population_*`: union counts over all final agents in a run.",
                "",
                "Files:",
                "",
                f"- `{per_run_name}`: one row per simulation run.",
                f"- `{aggregate_name}`: condition means and standard deviations over seeds.",
                f"- `{compact_name}`: narrower condition table with the main reviewer-facing counts.",
                "- `reviewer_counts_selected.{png,pdf}`: compact diagnostic plot for "
                "adoption-probability, cascade-targeting, population-split, and "
                "language-variant conditions.",
                "- `reviewer_counts_all_conditions.{png,pdf}`: same metrics for "
                "all final system configurations in the compact table.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count final suppletive lexemes, signatures, and paradigms."
    )
    parser.add_argument(
        "--run-root",
        action="append",
        required=True,
        help="Root containing family=*/condition=*/seed=* run directories.",
    )
    parser.add_argument(
        "--tick",
        type=int,
        default=2000,
        help="Lexicon tick to analyze. Default: 2000.",
    )
    parser.add_argument(
        "--output-dir",
        default="exploratory_experiments/results/tables/final_system_counts",
        help="Directory for per-run and aggregated TSV outputs.",
    )
    parser.add_argument(
        "--distance-thresholds",
        default="0.25,0.5,0.75",
        help=(
            "Comma-separated normalized edit-distance thresholds for "
            "distance-defined suppletion. Default: 0.25,0.5,0.75."
        ),
    )
    parser.add_argument(
        "--primary-distance-threshold",
        type=float,
        default=0.5,
        help="Threshold used for compact-table suppletive lexeme columns.",
    )
    parser.add_argument(
        "--allow-missing-tick",
        action="store_true",
        help="Write missing-tick rows instead of failing.",
    )
    parser.add_argument(
        "--population-split-component-output-dir",
        default=None,
        help=(
            "Optional directory for the population_split component-level count "
            "figure/table."
        ),
    )
    parser.add_argument(
        "--population-split-component-run-root",
        default=None,
        help=(
            "Run root for population_split component counts. Defaults to the "
            "first --run-root."
        ),
    )
    args = parser.parse_args()
    distance_thresholds = _parse_thresholds(args.distance_thresholds)
    if args.primary_distance_threshold not in distance_thresholds:
        distance_thresholds = sorted(
            set(distance_thresholds + [args.primary_distance_threshold])
        )

    roots = [Path(root) for root in args.run_root]
    run_dirs = _find_run_dirs(roots)
    if not run_dirs:
        raise SystemExit("No run directories found.")

    per_run_rows = [
        summarize_run(
            dataset=dataset,
            run_dir=run_dir,
            tick=args.tick,
            strict_tick=not args.allow_missing_tick,
            distance_thresholds=distance_thresholds,
        )
        for dataset, run_dir in run_dirs
    ]
    aggregate = aggregate_rows(per_run_rows, distance_thresholds)
    compact = compact_aggregate_rows(
        aggregate,
        primary_distance_threshold=args.primary_distance_threshold,
    )

    output_dir = Path(args.output_dir)
    per_run_path = output_dir / "final_system_counts_per_run.tsv"
    aggregate_path = output_dir / "final_system_counts_by_condition.tsv"
    compact_path = output_dir / "final_system_counts_compact_by_condition.tsv"
    _write_tsv(per_run_path, per_run_rows)
    _write_tsv(aggregate_path, aggregate)
    _write_tsv(compact_path, compact)
    _write_readme(
        output_dir / "README.md",
        tick=args.tick,
        per_run_name=per_run_path.name,
        aggregate_name=aggregate_path.name,
        compact_name=compact_path.name,
    )
    print(str(per_run_path.resolve()))
    print(str(aggregate_path.resolve()))
    print(str(compact_path.resolve()))

    if args.population_split_component_output_dir:
        component_root = Path(args.population_split_component_run_root or roots[0])
        component_paths = write_population_split_component_outputs(
            run_root=component_root,
            tick=args.tick,
            distance_thresholds=distance_thresholds,
            primary_distance_threshold=args.primary_distance_threshold,
            output_dir=Path(args.population_split_component_output_dir),
        )
        for path in component_paths:
            print(str(path.resolve()))


if __name__ == "__main__":
    main()
