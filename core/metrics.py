"""Metric helpers for collecting time-series data from a simulation."""

from typing import Dict
import core.forms.synonyms as syn
from pathlib import Path
from PIL import Image, ImageDraw
import re
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx
import math
from typing import List
from core.config import OutputConfig


class DataCollector:
    """Coordinator for simulation outputs (reports/writers).

    Lives here to avoid extra modules. Delegates to artifacts/finalize.
    """

    def __init__(self, output: OutputConfig, data_dir: str):
        self.output = output
        self.data_dir = data_dir

    def report_tick(self, population, tick: int) -> None:
        report_tick(population, tick, data_dir=self.data_dir, output=self.output)

    def finalize(self) -> None:
        finalize_reports(data_dir=self.data_dir, output=self.output)


# ─── helpers (internal) ────────────────────────────────────────────────────── #

def _resolve_dirs(data_dir: str):
    base_dir = "data"
    if not data_dir:
        resolved = Path(base_dir) / "default"
    else:
        p = Path(data_dir)
        resolved = p if p.is_absolute() or str(p).startswith(base_dir) else Path(base_dir) / p

    agent_stats_dir = resolved / "agent_stats"
    pop_stats_dir = resolved / "pop_stats"
    summary_stats_dir = resolved / "summary_stats"
    agent_imgs_dir = agent_stats_dir / "images"
    agent_lex_dir = agent_stats_dir / "lexicons"
    agent_sigs_dir = agent_stats_dir / "signatures"
    morph_images_dir = pop_stats_dir / "morph_images"

    # Ensure top-level dirs exist; subdirs created as needed
    pop_stats_dir.mkdir(parents=True, exist_ok=True)
    summary_stats_dir.mkdir(parents=True, exist_ok=True)

    return {
        "resolved": resolved,
        "agent_stats_dir": agent_stats_dir,
        "pop_stats_dir": pop_stats_dir,
        "summary_stats_dir": summary_stats_dir,
        "agent_imgs_dir": agent_imgs_dir,
        "agent_lex_dir": agent_lex_dir,
        "agent_sigs_dir": agent_sigs_dir,
        "morph_images_dir": morph_images_dir,
    }


def _write_pop_timeseries(tick: int, pop_stats_dir: Path, reward: Dict[str, float]) -> None:
    path = pop_stats_dir / "pop_statistics.txt"
    if not path.exists():
        keys = sorted(reward.keys())
        header = "\t".join(["tick"] + keys)
        path.write_text(header + "\n")
    header_line = path.read_text().splitlines()[0]
    cols = header_line.split("\t")
    keys_in_order = cols[1:]
    values = [str(tick)] + [f"{float(reward.get(k, 0.0))}" for k in keys_in_order]
    with path.open("a") as stm:
        stm.write("\t".join(values) + "\n")


def _write_agent_detailed_stats(population, tick: int, detailed_dir: Path) -> None:
    detailed_dir.mkdir(parents=True, exist_ok=True)
    for ag in population.agents:
        detailed_path = detailed_dir / f"agent_{ag.idx}.txt"
        with detailed_path.open("a") as stm:
            stm.write(f"=== Tick {tick:02d} ===\n")
            stm.write(f"{ag}\n")

            patterns = ag.morphology.stem_alternate_pattern_stats()
            pp = ag.morphology.pattern_probability_mass
            for i, pat in enumerate(patterns):
                stm.write(f"Pattern {i}:\t{pat}\t{pp[pat]:0.4f}\t{len(patterns[pat])}\n")
                for inst in patterns[pat][:5]:
                    stm.write(f"{inst}\n")

            ss = ag.morphology.create_synonym_system()
            stm.write(f"{ss.variation_cost}=\n")
            stm.write(f"{ss.weighted_variation_cost=:0.2f}\n")
            stm.write(f"{ss.individual_cost}=\n")
            stm.write(f"{ss.weighted_individual_cost=:0.2f}\n")
            stm.write(f"{ss.signature_cost=:0.2f}\n")
            for size in ss.variation:
                stm.write(
                    " ".join([str(size), f"{ss.variation_probs[size]:0.4f}:"] +
                              [syn.signature_to_string(s, add_one=False)
                               for s in ss.variation[size]])
                    + "\n"
                )


def _write_agent_lexicons(population, tick: int, agent_lex_dir: Path) -> None:
    agent_lex_dir.mkdir(parents=True, exist_ok=True)
    for ag in population.agents:
        ag.morphology.write_lexicon(
            agent_lex_dir / f"agent_{ag.idx}_{tick:02d}_lexicon.txt"
        )


def _write_agent_images(population, agent_imgs_dir: Path) -> None:
    agent_imgs_dir.mkdir(parents=True, exist_ok=True)
    for ag in population.agents:
        ss = ag.morphology.create_synonym_system()
        img = ss.summary_image(prob_sort=True)
        img.save(agent_imgs_dir / f"agent_{ag.idx:02d}.png")


def _write_agent_signatures(population, tick: int, agent_sigs_dir: Path) -> None:
    agent_sigs_dir.mkdir(parents=True, exist_ok=True)
    for ag in population.agents:
        with open(agent_sigs_dir / f"agent_{ag.idx}_{tick:02d}_sigs.tsv", "w") as s:
            for i in range(len(ag.morphology.stem_list)):
                sig = ag.morphology.stem_alternation_signature(i)
                trunc_sig = ag.morphology.prob_threshold_signature(i, prob=1e-6)
                tag = 1 if sig == trunc_sig else 0
                s.write(f"{tag}\t{sig}\t{trunc_sig}\n")


def _write_morph_frames(population, morph_images_dir: Path, tick: int) -> None:
    morph_images_dir.mkdir(parents=True, exist_ok=True)
    imgs = [ag.morphology.create_synonym_system().summary_image(prob_sort=True)
            for ag in population.agents]
    height = max((img.height for img in imgs), default=None)
    syn.summary_image_table(imgs, height=height).save(morph_images_dir / f"all_agents_{tick:02d}.png")


def _ensure_network_dirs(pop_stats_dir: Path):
    net_ent_dir = pop_stats_dir / "network_entropy"
    net_cmp_dir = pop_stats_dir / "network_complexity"
    net_ent_dir.mkdir(parents=True, exist_ok=True)
    net_cmp_dir.mkdir(parents=True, exist_ok=True)
    return net_ent_dir, net_cmp_dir


def _compute_network_scales(pop_stats_dir: Path, ent_vals: List[float], cmp_vals: List[float]):
    scale_path = pop_stats_dir / "net_scale.json"
    if scale_path.exists():
        import json as _json
        scales = _json.loads(scale_path.read_text())
        return (
            float(scales["entropy"]["vmin"]),
            float(scales["entropy"]["vmax"]),
            float(scales["complexity"]["vmin"]),
            float(scales["complexity"]["vmax"]),
        )
    # compute and persist
    e_min, e_max = (min(ent_vals), max(ent_vals)) if ent_vals else (0.0, 1.0)
    c_min, c_max = (min(cmp_vals), max(cmp_vals)) if cmp_vals else (0.0, 1.0)
    def _pad(lo, hi):
        if hi == lo:
            pad = max(1e-6, 2.0 * abs(hi))
        else:
            pad = 2.0 * (hi - lo)
        return lo - pad, hi + pad
    entropy_vmin, entropy_vmax = _pad(e_min, e_max)
    complexity_vmin, complexity_vmax = _pad(c_min, c_max)
    try:
        import json as _json
        scale_path.write_text(_json.dumps({
            "entropy": {"vmin": entropy_vmin, "vmax": entropy_vmax},
            "complexity": {"vmin": complexity_vmin, "vmax": complexity_vmax},
        }))
    except Exception:
        pass
    return entropy_vmin, entropy_vmax, complexity_vmin, complexity_vmax


def _draw_network(population, metric_map: Dict[int, float], title: str, out_path: Path, cmap_name: str, vmin: float, vmax: float, tick: int):
    G = population.graph
    nodes = sorted(G.nodes())
    values = [metric_map.get(n, 0.0) for n in nodes]
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = mpl.cm.get_cmap(cmap_name)
    colors = [cmap(norm(v)) for v in values]
    pos = nx.spring_layout(G, seed=42)
    fig, ax = plt.subplots(figsize=(6, 6))
    try:
        nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=300, edgecolors='black', ax=ax)
        nx.draw_networkx_edges(G, pos, alpha=0.4, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.7)
        cbar.set_label(title)
        ax.set_title(f"{title} — t={tick:02d}")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches='tight')
    finally:
        plt.close(fig)


def _write_network_frames(population, pop_stats_dir: Path, tick: int) -> None:
    net_ent_dir, net_cmp_dir = _ensure_network_dirs(pop_stats_dir)
    # collect per-agent metrics
    ent_by_agent = {}
    cmp_by_agent = {}
    for ag in population.agents:
        stats = ag.morphology.compute_morphology_statistics()
        ent_by_agent[ag.idx] = float(stats.get("stem_alternation_entropy", 0.0))
        cmp_by_agent[ag.idx] = float(stats.get("complexity", 0.0))
    entropy_vmin, entropy_vmax, complexity_vmin, complexity_vmax = _compute_network_scales(
        pop_stats_dir, list(ent_by_agent.values()), list(cmp_by_agent.values())
    )
    _draw_network(
        population,
        ent_by_agent,
        "Agent entropy",
        net_ent_dir / f"net_entropy_{tick:02d}.png",
        cmap_name="plasma",
        vmin=entropy_vmin,
        vmax=entropy_vmax,
        tick=tick,
    )
    _draw_network(
        population,
        cmp_by_agent,
        "Agent complexity",
        net_cmp_dir / f"net_complexity_{tick:02d}.png",
        cmap_name="viridis",
        vmin=complexity_vmin,
        vmax=complexity_vmax,
        tick=tick,
    )


def _build_gif(src_dir: Path, pattern: str, out_path: Path, duration_ms: int = 400):
    try:
        frames = []
        max_w, max_h = 0, 0
        paths = sorted(src_dir.glob(pattern))
        for p in paths:
            with Image.open(p) as im:
                max_w = max(max_w, im.width)
                max_h = max(max_h, im.height)
        for p in paths:
            with Image.open(p) as im:
                frame = Image.new("RGB", (max_w, max_h), (255, 255, 255))
                frame.paste(im, (0, 0))
                # Try to overlay tick label inferred from filename
                try:
                    m = re.search(r"(\d+)$", p.stem)
                    t_str = m.group(1) if m else None
                    if t_str is not None:
                        draw = ImageDraw.Draw(frame)
                        label = f"t={t_str}"
                        pad = 4
                        w, h = draw.textlength(label), 12
                        box = (pad, pad, pad + int(w) + 6, pad + h + 6)
                        draw.rectangle(box, fill=(0, 0, 0))
                        draw.text((pad + 3, pad + 3), label, fill=(255, 255, 255))
                except Exception:
                    pass
                frames.append(frame)
        if len(frames) >= 1:
            frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=1)
    except Exception:
        # Non-fatal; skip GIF if frames not ready
        pass

def report_tick(population, tick: int, *, data_dir: str = None, output: OutputConfig = None) -> Dict[str, float]:
    """Write per-tick outputs for generation ``tick``.

    Returns the population-level reward dict for convenience.
    """
    if output is None:
        output = OutputConfig()
    dirs = _resolve_dirs(data_dir)
    agent_stats_dir = dirs["agent_stats_dir"]
    pop_stats_dir = dirs["pop_stats_dir"]
    summary_stats_dir = dirs["summary_stats_dir"]
    agent_imgs_dir = dirs["agent_imgs_dir"]
    agent_lex_dir = dirs["agent_lex_dir"]
    agent_sigs_dir = dirs["agent_sigs_dir"]
    morph_images_dir = dirs["morph_images_dir"]

    reward = population.compute_system_rewards()
    # Write population-level rewards to a single TSV with header, append per tick
    if output.pop_stats.write_timeseries:
        _write_pop_timeseries(tick, pop_stats_dir, reward)

    # Per-agent outputs
    snapshot_tick = (tick % max(1, int(output.interval))) == 0 or tick == 0

    detailed_dir = agent_stats_dir / "detailed_stats"
    if output.agent_stats.detailed_stats and snapshot_tick:
        _write_agent_detailed_stats(population, tick, detailed_dir)
    if output.agent_stats.lexicons and snapshot_tick:
        _write_agent_lexicons(population, tick, agent_lex_dir)
    if output.agent_stats.images and snapshot_tick:
        _write_agent_images(population, agent_imgs_dir)
    if output.agent_stats.signatures and snapshot_tick:
        _write_agent_signatures(population, tick, agent_sigs_dir)

    if output.pop_stats.morph_frames and snapshot_tick:
        _write_morph_frames(population, morph_images_dir, tick)

    # ───────────────────── signature S-curves (population-level) ──────────────────── #
    # For each agent, compute the proportion of its lexicon covered by each distinct
    # signature; then average these proportions across agents. Persist a wide TSV
    # time series with dynamic columns (new signatures added over time; backfilled
    # with zeros for previous ticks).
    sig_props_sum = {}
    agent_count = max(1, len(population.agents))
    for ag in population.agents:
        sig_counts = ag.morphology.compute_signature_statistics()
        total_lexemes = len(ag.morphology.stem_list)
        if total_lexemes <= 0:
            continue
        for sig_tuple, count in sig_counts.items():
            sig_key = syn.signature_to_string(sig_tuple, add_one=False)
            prop = float(count) / float(total_lexemes)
            sig_props_sum[sig_key] = sig_props_sum.get(sig_key, 0.0) + prop
    # Average across agents
    sig_props_avg = {k: (v / agent_count) for k, v in sig_props_sum.items()}

    sig_ts_path = pop_stats_dir / "signature_proportions.tsv"
    if not sig_ts_path.exists():
        cols = sorted(sig_props_avg.keys())
        header = "\t".join(["tick"] + cols)
        with sig_ts_path.open("w") as stm:
            stm.write(header + "\n")
            row = [str(tick)] + [f"{float(sig_props_avg.get(c, 0.0)):.6f}" for c in cols]
            stm.write("\t".join(row) + "\n")
    else:
        lines = sig_ts_path.read_text().splitlines()
        if not lines:
            cols = sorted(sig_props_avg.keys())
            header = "\t".join(["tick"] + cols)
            with sig_ts_path.open("w") as stm:
                stm.write(header + "\n")
                row = [str(tick)] + [f"{float(sig_props_avg.get(c, 0.0)):.6f}" for c in cols]
                stm.write("\t".join(row) + "\n")
        else:
            old_header = lines[0].split("\t")
            old_cols = old_header[1:]
            new_cols_set = set(old_cols) | set(sig_props_avg.keys())
            new_cols = sorted(new_cols_set)
            if new_cols == old_cols:
                # Append row in existing order
                row = [str(tick)] + [f"{float(sig_props_avg.get(c, 0.0)):.6f}" for c in old_cols]
                with sig_ts_path.open("a") as stm:
                    stm.write("\t".join(row) + "\n")
            else:
                # Rewrite entire file with expanded header; backfill zeros for prior rows
                prior_rows = []
                for ln in lines[1:]:
                    if not ln.strip():
                        continue
                    parts = ln.split("\t")
                    tick_val = parts[0]
                    vals = parts[1:]
                    row_map = {col: float(val) if val else 0.0 for col, val in zip(old_cols, vals)}
                    prior_rows.append((tick_val, row_map))
                with sig_ts_path.open("w") as stm:
                    stm.write("\t".join(["tick"] + new_cols) + "\n")
                    for t_str, row_map in prior_rows:
                        vals = [f"{float(row_map.get(c, 0.0)):.6f}" for c in new_cols]
                        stm.write("\t".join([t_str] + vals) + "\n")
                    # Current row
                    curr_vals = [f"{float(sig_props_avg.get(c, 0.0)):.6f}" for c in new_cols]
                    stm.write("\t".join([str(tick)] + curr_vals) + "\n")

    # ───────────────────────── network visualizations ─────────────────────── #
    # Per-agent metrics: entropy and complexity
    if output.pop_stats.network_frames and snapshot_tick:
        _write_network_frames(population, pop_stats_dir, tick)

    net_ent_dir = pop_stats_dir / "network_entropy"
    net_cmp_dir = pop_stats_dir / "network_complexity"

    # network frames creation moved into _write_network_frames; keep dirs for GIFs

    # Save GIFs into summary_stats directory; do not embed loop param (play once)
    if output.summary_stats.gifs.build_during_run:
        if output.pop_stats.network_frames:
            _build_gif(net_ent_dir, "net_entropy_*.png", summary_stats_dir / "entropy_evolution.gif")
            _build_gif(net_cmp_dir, "net_complexity_*.png", summary_stats_dir / "complexity_evolution.gif")
        if output.pop_stats.morph_frames:
            _build_gif(morph_images_dir, "all_agents_*.png", summary_stats_dir / "morphology_evolution.gif")

    return reward


def finalize_reports(data_dir: str = None, output: OutputConfig = None) -> None:
    """Post-run summaries: line plots and GIF stitching.

    Reads pop_stats/pop_statistics.txt and writes PNG time series for
    - population complexity
    - population entropy
    - transfers (summed across agents)
    """
    base_dir = "data"
    if not data_dir:
        resolved = Path(base_dir) / "default"
    else:
        p = Path(data_dir)
        resolved = p if p.is_absolute() or str(p).startswith(base_dir) else Path(base_dir) / p

    pop_stats_dir = resolved / "pop_stats"
    if output is None:
        output = OutputConfig()
    summary_stats_dir = resolved / "summary_stats"
    summary_stats_dir.mkdir(parents=True, exist_ok=True)
    stats_path = pop_stats_dir / "pop_statistics.txt"
    if not stats_path.exists():
        return

    lines: List[str] = stats_path.read_text().splitlines()
    if not lines:
        return
    header = lines[0].split("\t")
    rows = [ln.split("\t") for ln in lines[1:] if ln.strip()]
    # Build column index map
    col_idx = {name: i for i, name in enumerate(header)}

    def _plot_series(col_name: str, title: str, out_path: Path) -> None:
        if col_name not in col_idx:
            return
        try:
            ticks = [int(r[col_idx["tick"]]) for r in rows]
            vals = [float(r[col_idx[col_name]]) for r in rows]
        except Exception:
            return
        fig, ax = plt.subplots(figsize=(7, 4))
        try:
            ax.plot(ticks, vals, marker="o", linewidth=2)
            ax.set_xlabel("tick")
            ax.set_ylabel(col_name)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_path, bbox_inches='tight')
        finally:
            plt.close(fig)

    if output.summary_stats.finalize_plots:
        _plot_series(
            "complexity_population",
            "Population complexity over time",
            summary_stats_dir / "population_complexity.png",
        )
        _plot_series(
            "stem_alternation_entropy_population",
            "Population entropy over time",
            summary_stats_dir / "population_entropy.png",
        )
        _plot_series(
            "transfers",
            "Transfers over time",
            summary_stats_dir / "transfers.png",
        )

    # Plot S-curves for signatures
    sig_ts_path = pop_stats_dir / "signature_proportions.tsv"
    if output.summary_stats.finalize_plots and sig_ts_path.exists():
        lines = sig_ts_path.read_text().splitlines()
        if lines:
            header = lines[0].split("\t")
            rows = [ln.split("\t") for ln in lines[1:] if ln.strip()]
            col_idx = {name: i for i, name in enumerate(header)}
            if "tick" in col_idx and len(header) > 1:
                try:
                    ticks = [int(r[col_idx["tick"]]) for r in rows]
                    fig, ax = plt.subplots(figsize=(9, 5))
                    try:
                        # Plot each signature column
                        for col in header[1:]:
                            vals = [float(r[col_idx[col]]) if r[col_idx[col]] != "" else 0.0 for r in rows]
                            ax.plot(ticks, vals, linewidth=1.6, label=col)
                        ax.set_xlabel("tick")
                        ax.set_ylabel("proportion of lexicon (avg across agents)")
                        ax.set_title("Signature S-curves over time")
                        ax.grid(True, alpha=0.3)
                        ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.02, 1.0))
                        fig.tight_layout()
                        fig.savefig(summary_stats_dir / "signature_s_curves.png", bbox_inches='tight')
                    finally:
                        plt.close(fig)
                except Exception:
                    pass

    # Build GIFs at end if requested and images exist
    if output.summary_stats.gifs.build_at_end:
        def _exists_any(p: Path, pattern: str) -> bool:
            try:
                return any(p.glob(pattern))
            except Exception:
                return False
        net_ent_dir = resolved / "pop_stats" / "network_entropy"
        net_cmp_dir = resolved / "pop_stats" / "network_complexity"
        morph_images_dir = resolved / "pop_stats" / "morph_images"
        def _build_gif(src_dir: Path, pattern: str, out_path: Path, duration_ms: int = 400):
            try:
                frames = []
                max_w, max_h = 0, 0
                paths = sorted(src_dir.glob(pattern))
                for p in paths:
                    with Image.open(p) as im:
                        max_w = max(max_w, im.width)
                        max_h = max(max_h, im.height)
                for p in paths:
                    with Image.open(p) as im:
                        frame = Image.new("RGB", (max_w, max_h), (255, 255, 255))
                        frame.paste(im, (0, 0))
                        frames.append(frame)
                if len(frames) >= 1:
                    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=1)
            except Exception:
                pass
        if output.pop_stats.network_frames and _exists_any(net_ent_dir, "net_entropy_*.png"):
            _build_gif(net_ent_dir, "net_entropy_*.png", summary_stats_dir / "entropy_evolution.gif")
        if output.pop_stats.network_frames and _exists_any(net_cmp_dir, "net_complexity_*.png"):
            _build_gif(net_cmp_dir, "net_complexity_*.png", summary_stats_dir / "complexity_evolution.gif")
        if output.pop_stats.morph_frames and _exists_any(morph_images_dir, "all_agents_*.png"):
            _build_gif(morph_images_dir, "all_agents_*.png", summary_stats_dir / "morphology_evolution.gif")