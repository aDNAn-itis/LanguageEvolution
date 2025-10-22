"""Post-hoc prevalence and plotting for cell variants.

Aggregates agent lexicon snapshots to a wide TSV of per-tick cell-form
prevalence, and optionally plots S-curves for selected cells.

Examples:
  # Compute TSV
  python -m analysis.posthoc_prevalence --run-dir data/default

  # Compute only specific cells (expression form)
  python -m analysis.posthoc_prevalence --run-dir data/default --pairs '[(0,1), (3,2)]'

  # Plot from existing TSV
  python -m analysis.posthoc_prevalence --tsv data/default/pop_stats/cell_variant_prevalence_from_lexicons.tsv \
    --plot-out data/default/summary_stats/cell_scurves_pairs.png --pairs-plot '[(0,1), (3,2)]'

  # One-shot compute + plot
  python -m analysis.posthoc_prevalence --run-dir data/default --pairs '[(0,1), (3,2)]' \
    --plot-out data/default/summary_stats/cell_scurves_pairs.png
"""

import re
import ast
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict

_LEXICON_FILENAME_RE = re.compile(r"agent_(?P<agent>\d+)_(?P<tick>\d+)_lexicon\.txt$")


def _parse_lexicon_line(line: str) -> Tuple[str, List[str]]:
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 7:
        return "", []
    stem = parts[5]
    forms_field = parts[6]
    forms = forms_field.split(" ") if forms_field else []
    return stem, forms


def _append_wide_timeseries(tsv_path: Path, tick_val: int, row_map: Dict[str, float]) -> None:
    if not tsv_path.exists():
        cols = sorted(row_map.keys())
        header = "\t".join(["tick"] + cols)
        with tsv_path.open("w") as stm:
            stm.write(header + "\n")
            stm.write("\t".join([str(tick_val)] + [f"{row_map.get(c, 0.0):.6f}" for c in cols]) + "\n")
        return

    lines = tsv_path.read_text().splitlines()
    old_header = lines[0].split("\t")
    old_cols = old_header[1:]
    new_cols = sorted(set(old_cols) | set(row_map.keys()))
    if new_cols == old_cols:
        with tsv_path.open("a") as stm:
            stm.write("\t".join([str(tick_val)] + [f"{row_map.get(c, 0.0):.6f}" for c in old_cols]) + "\n")
    else:
        prior_rows = []
        for ln in lines[1:]:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            t_prev = parts[0]
            vals = parts[1:]
            row_prev = {col: float(val) if val else 0.0 for col, val in zip(old_cols, vals)}
            prior_rows.append((t_prev, row_prev))
        with tsv_path.open("w") as stm:
            stm.write("\t".join(["tick"] + new_cols) + "\n")
            for t_prev, row_prev in prior_rows:
                stm.write("\t".join([t_prev] + [f"{row_prev.get(c, 0.0):.6f}" for c in new_cols]) + "\n")
            stm.write("\t".join([str(tick_val)] + [f"{row_map.get(c, 0.0):.6f}" for c in new_cols]) + "\n")


def _group_lexicon_files_by_tick(agent_lex_dir: Path) -> Dict[int, List[Path]]:
    files_by_tick: Dict[int, List[Path]] = defaultdict(list)
    for p in sorted(agent_lex_dir.glob("agent_*_*_lexicon.txt")):
        m = _LEXICON_FILENAME_RE.search(p.name)
        if not m:
            continue
        t = int(m.group("tick"))
        files_by_tick[t].append(p)
    return files_by_tick


def _infer_stem_index_map(agent_lex_dir: Path, files_by_tick: Dict[int, List[Path]]) -> Dict[str, int]:
    # Prefer an agent_0 lexicon for a stable ordering; otherwise use the first available file
    seed_files = sorted(agent_lex_dir.glob("agent_0_*_lexicon.txt"))
    if not seed_files:
        seed_files = sorted([p for lst in files_by_tick.values() for p in lst])[:1]
    stems: List[str] = []
    if seed_files:
        with seed_files[0].open("r") as f:
            for ln in f:
                stem, forms = _parse_lexicon_line(ln)
                if stem and forms:
                    stems.append(stem)
    if not stems:
        raise RuntimeError("Could not infer stem order from lexicons.")
    return {s: i for i, s in enumerate(stems)}


def _compute_prevalence_row_for_tick(
    files: List[Path],
    stem_to_idx: Dict[str, int],
    n_agents: int,
    include_pairs: Optional[Set[Tuple[int, int]]],
) -> Dict[str, float]:
    counts: Dict[Tuple[int, int], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for p in files:
        with p.open("r") as f:
            for ln in f:
                stem, forms = _parse_lexicon_line(ln)
                if not stem or not forms:
                    continue
                stem_idx = stem_to_idx.get(stem)
                if stem_idx is None:
                    continue
                for slot_idx, form in enumerate(forms):
                    if include_pairs and (stem_idx, slot_idx) not in include_pairs:
                        continue
                    counts[(stem_idx, slot_idx)][form] += 1
    row: Dict[str, float] = {}
    denom = float(max(1, n_agents))
    for (stem_idx, slot_idx), form_counts in counts.items():
        for form, c in form_counts.items():
            key = f"({stem_idx},{slot_idx}):{form}"
            row[key] = c / denom
    return row


def compute_cell_variant_prevalence_from_lexicons(
    agent_lex_dir: Path,
    pop_stats_dir: Path,
    out_name: str = "cell_variant_prevalence_from_lexicons.tsv",
    include_pairs: Optional[Set[Tuple[int, int]]] = None,
) -> Path:
    agent_lex_dir = Path(agent_lex_dir)
    pop_stats_dir = Path(pop_stats_dir)
    pop_stats_dir.mkdir(parents=True, exist_ok=True)

    files_by_tick = _group_lexicon_files_by_tick(agent_lex_dir)
    if not files_by_tick:
        raise FileNotFoundError(f"No lexicon snapshots under {agent_lex_dir}")

    stem_to_idx = _infer_stem_index_map(agent_lex_dir, files_by_tick)

    out_path = pop_stats_dir / out_name
    if out_path.exists():
        out_path.unlink()

    for tick in sorted(files_by_tick.keys()):
        files = files_by_tick[tick]
        agent_ids = set()
        for p in files:
            m = _LEXICON_FILENAME_RE.search(p.name)
            if m:
                agent_ids.add(int(m.group("agent")))
        n_agents = len(agent_ids)
        row = _compute_prevalence_row_for_tick(files, stem_to_idx, n_agents, include_pairs)
        _append_wide_timeseries(out_path, tick, row)

    return out_path


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Compute and/or plot cell-variant S-curves from agent lexicons.")
    ap.add_argument("--run-dir", help="Path to data/<run> directory; derives agent_stats/lexicons and pop_stats")
    ap.add_argument("--out-name", default="cell_variant_prevalence_from_lexicons.tsv", help="Output TSV name under pop_stats/")
    ap.add_argument("--pairs", help="Python/JSON-like list of (stem,slot) pairs, e.g. '[(0,1),(3,2)]'")
    ap.add_argument("--tsv", help="Path to an existing prevalence TSV (skip compute)")
    ap.add_argument("--plot-out", help="Output PNG for S-curve plot")
    ap.add_argument("--pairs-plot", help="Python/JSON-like list of (stem,slot) pairs for plotting")
    ap.add_argument("--min-peak", type=float, default=0.05, help="Minimum peak prevalence to include a series")
    ap.add_argument("--max-series", type=int, default=40, help="Maximum series to plot")

    args = ap.parse_args()

    run_dir = Path(args.run_dir)

    tsv_path = Path(args.tsv) if args.tsv else None
    if tsv_path is None:
        if not run_dir:
            raise SystemExit("Provide --run-dir or --tsv")
        agent_lex_dir = run_dir / "agent_stats" / "lexicons"
        pop_stats_dir = run_dir / "pop_stats"
        include_pairs: Optional[Set[Tuple[int, int]]] = None
        if args.pairs:
            try:
                obj = ast.literal_eval(args.pairs)
                if isinstance(obj, (list, tuple)):
                    include_pairs = include_pairs or set()
                    for it in obj:
                        if isinstance(it, (list, tuple)) and len(it) == 2:
                            include_pairs.add((int(it[0]), int(it[1])))
            except Exception:
                pass
        tsv_path = compute_cell_variant_prevalence_from_lexicons(
            agent_lex_dir,
            pop_stats_dir,
            out_name=args.out_name,
            include_pairs=include_pairs,
        )
        print(str(tsv_path.resolve()))

    # Optional plotting
    if args.plot_out:
        from core.viz import plot_cell_variant_s_curves

        out_png = Path(args.plot_out)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        cells: Optional[Set[Tuple[int, int]]] = None
        if args.pairs_plot:
            try:
                obj = ast.literal_eval(args.pairs_plot)
                if isinstance(obj, (list, tuple)):
                    cells = set()
                    for it in obj:
                        if isinstance(it, (list, tuple)) and len(it) == 2:
                            cells.add((int(it[0]), int(it[1])))
            except Exception:
                pass
        plot_cell_variant_s_curves(
            tsv_path=tsv_path,
            out_path=out_png,
            cells=cells,
            min_peak=args.min_peak,
            max_series=args.max_series,
        )
        print(str(out_png.resolve()))


if __name__ == "__main__":
    main()

