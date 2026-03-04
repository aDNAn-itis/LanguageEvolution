from typing import Dict
import core.forms.synonyms as syn
from pathlib import Path
from core.viz import (
    build_gif,
    build_gif_if_exists,
    plot_series_from_tsv,
    plot_signature_s_curves,
    draw_network,
)
from typing import List
import json as _json
import shutil


class DataCollector:
    """Coordinator for writing simulation artifacts and summary visualizations.

    DataCollector centralizes directory management and periodic reporting for a
    simulation run. It writes per-tick metrics, agent-level artifacts, population
    frames, and end-of-run plots/animations to a structured directory tree under
    ``data/<run_name>/``.

    Parameters
    ----------
    log_frequency : int
        Snapshot cadence (in ticks) for artifacts such as images, lexicons, and
        signatures. Per-tick time series can still be written every tick when
        enabled; snapshot artifacts are gated by ``tick % log_frequency == 0``.
    data_dir : str
        Output root for this run. If empty, defaults to ``data/default``. If a
        relative path not starting with ``data/`` is provided, it is created under
        ``data/``.
    overwrite_output_dir : bool
        When True, an existing output directory at initialisation is deleted and
        recreated.
    agent_stats : dict
        Feature switches for agent-level outputs. Supported keys include:
        - ``detailed_stats``: write human-readable per-agent diagnostics
        - ``lexicons``: write per-agent lexicon dumps
        - ``images``: write per-agent morphology summary images
        - ``signatures``: write per-agent signature tables
    pop_stats : dict
        Feature switches for population-level outputs. Supported keys include:
        - ``write_timeseries``: append population-wide metric TSV each tick
        - ``morph_frames``: render grid images of all agents at snapshot ticks
        - ``signature_prevalence``: write wide TSV of signature presence by tick
        - ``network_frames``: render network heatmaps (entropy/complexity)
        - ``fixed_scales``: optional color scale dict for network frames
    summary_stats : dict
        Feature switches for summary plots and animations. Supported keys include:
        - ``finalise_plots``: write PNG time series at end of run
        - ``gifs``: ``{"build_during_run": bool, "build_at_end": bool}``

    Attributes
    ----------
    agent_stats_dir, pop_stats_dir, summary_stats_dir : pathlib.Path
        Created output directories for artifacts.
    agent_imgs_dir, agent_lex_dir, agent_sigs_dir, morph_images_dir : pathlib.Path
        Subdirectories for specific artifact types.

    Behavior
    --------
    - ``report_tick(population, tick)`` computes population rewards, derives
      ``transfers_per_tick`` from the cumulative ``transfers`` metric, writes
      enabled per-tick and snapshot artifacts, and can stitch GIFs during the run.
    - ``finalise_reports()`` generates end-of-run plots and optionally stitches
      GIFs from any accumulated frames.

    Notes
    -----
    This class creates directories and writes files; usage is side-effectful and
    deterministic given the same simulation state and configuration.
    """

    def __init__(
        self,
        log_frequency: int,
        data_dir: str,
        overwrite_output_dir: bool,
        agent_stats: dict,
        pop_stats: dict,
        summary_stats: dict,
    ):
        self.log_frequency = log_frequency
        self.data_dir = data_dir
        self.overwrite_output_dir = overwrite_output_dir
        self.agent_stats = agent_stats
        self.pop_stats = pop_stats
        self.summary_stats = summary_stats
        self._resolve_dirs()
        # Track last cumulative transfers to compute per-tick deltas
        self._prev_cumulative_transfers = None

    def _resolve_dirs(self):
        base = Path("data")
        if not self.data_dir:
            resolved = base / "default"
        else:
            p = Path(self.data_dir)
            resolved = p if p.is_absolute() or str(p).startswith("data") else base / p
        if self.overwrite_output_dir:
            if resolved.exists() and resolved.is_dir():
                shutil.rmtree(resolved, ignore_errors=True)

        self.agent_stats_dir = resolved / "agent_stats"
        self.pop_stats_dir = resolved / "pop_stats"
        self.summary_stats_dir = resolved / "summary_stats"
        self.agent_imgs_dir = self.agent_stats_dir / "images"
        self.agent_lex_dir = self.agent_stats_dir / "lexicons"
        self.agent_sigs_dir = self.agent_stats_dir / "signatures"
        self.morph_images_dir = self.pop_stats_dir / "morph_images"

        self.agent_stats_dir.mkdir(parents=True, exist_ok=True)
        self.pop_stats_dir.mkdir(parents=True, exist_ok=True)
        self.summary_stats_dir.mkdir(parents=True, exist_ok=True)

    def _should_snapshot(self, tick: int) -> bool:
        return (tick % max(1, int(self.log_frequency))) == 0 or tick == 0

    def report_tick(self, population, tick: int) -> Dict[str, float]:
        """Write per-tick outputs for generation ``tick``.

        Returns the population-level reward dict for convenience.
        """
        reward = population.compute_system_rewards()
        # Derive per-tick transfers from cumulative total
        cur_total = float(reward.get("transfers", 0.0))
        if tick == 0 or self._prev_cumulative_transfers is None:
            per_tick = 0.0
        else:
            per_tick = max(0.0, cur_total - float(self._prev_cumulative_transfers))
        reward["transfers_per_tick"] = per_tick
        self._prev_cumulative_transfers = cur_total
        if self.pop_stats.get("write_timeseries", False):
            _write_pop_timeseries(tick, self.pop_stats_dir, reward)
        _write_agent_adoption_stats(population, tick, self.agent_stats_dir)

        snapshot_tick = self._should_snapshot(tick)

        detailed_dir = self.agent_stats_dir / "detailed_stats"

        if snapshot_tick:
            if self.agent_stats.get("detailed_stats", False):
                _write_agent_detailed_stats(population, tick, detailed_dir)
            if self.agent_stats.get("lexicons", False):
                _write_agent_lexicons(population, tick, self.agent_lex_dir)
            if self.agent_stats.get("images", False):
                _write_agent_images(population, self.agent_imgs_dir)
            if self.agent_stats.get("signatures", False):
                _write_agent_signatures(population, tick, self.agent_sigs_dir)
            if self.pop_stats.get("morph_frames", False):
                _write_morph_frames(population, self.morph_images_dir, tick)
            if self.pop_stats.get("signature_prevalence", False):
                _write_signature_prevalence(population, self.pop_stats_dir, tick)
            if self.pop_stats.get("network_frames", False):
                _write_network_frames(
                    population, self.pop_stats_dir, tick, self.pop_stats
                )

        net_ent_dir = self.pop_stats_dir / "network_entropy"
        net_cmp_dir = self.pop_stats_dir / "network_complexity"

        # ILM turnover records (written whenever there are pending records)
        pending = getattr(population, "_pending_turnover_records", [])
        if pending:
            for record in pending:
                _write_agent_turnover_tsv(tick, self.pop_stats_dir, record["mentor_map"])
                if self.agent_stats.get("detailed_stats", False):
                    _write_turnover_to_detailed_stats(
                        tick, detailed_dir, record["mentor_map"], record.get("form_examples", {})
                    )
            population._pending_turnover_records = []

        if self.summary_stats.get("gifs", {}).get("build_during_run", False):
            if self.pop_stats.get("network_frames", False):
                build_gif(
                    net_ent_dir,
                    "net_entropy_*.png",
                    self.summary_stats_dir / "entropy_evolution.gif",
                )
                build_gif(
                    net_cmp_dir,
                    "net_complexity_*.png",
                    self.summary_stats_dir / "complexity_evolution.gif",
                )
            if self.pop_stats.get("morph_frames", False):
                build_gif(
                    self.morph_images_dir,
                    "all_agents_*.png",
                    self.summary_stats_dir / "morphology_evolution.gif",
                )

        return reward

    def finalise_reports(self) -> None:
        """Post-run summaries: line plots and GIF stitching.

        Reads pop_stats/pop_statistics.txt and writes PNG time series for
        - population complexity
        - population entropy
        - transfers (summed across agents)
        """

        if self.summary_stats.get("finalise_plots", False):
            plot_series_from_tsv(
                self.pop_stats_dir / "pop_statistics.txt",
                "complexity_population",
                "Population complexity over time",
                self.summary_stats_dir / "population_complexity.png",
            )
            plot_series_from_tsv(
                self.pop_stats_dir / "pop_statistics.txt",
                "stem_alternation_entropy_population",
                "Population entropy over time",
                self.summary_stats_dir / "population_entropy.png",
            )
            plot_series_from_tsv(
                self.pop_stats_dir / "pop_statistics.txt",
                "transfers_per_tick",
                "Transfers per tick",
                self.summary_stats_dir / "transfers.png",
            )
            plot_signature_s_curves(
                self.pop_stats_dir / "signature_prevalence.tsv", self.summary_stats_dir
            )

        if self.summary_stats.get("gifs", {}).get("build_at_end", False):
            net_ent_dir = self.pop_stats_dir / "network_entropy"
            net_cmp_dir = self.pop_stats_dir / "network_complexity"
            morph_images_dir = self.pop_stats_dir / "morph_images"
            if self.pop_stats.get("network_frames", False):
                build_gif_if_exists(
                    net_ent_dir,
                    "net_entropy_*.png",
                    self.summary_stats_dir / "entropy_evolution.gif",
                )
                build_gif_if_exists(
                    net_cmp_dir,
                    "net_complexity_*.png",
                    self.summary_stats_dir / "complexity_evolution.gif",
                )
            if self.pop_stats.get("morph_frames", False):
                build_gif_if_exists(
                    morph_images_dir,
                    "all_agents_*.png",
                    self.summary_stats_dir / "morphology_evolution.gif",
                )


def _write_pop_timeseries(
    tick: int, pop_stats_dir: Path, reward: Dict[str, float]
) -> None:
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
            # Record the agent's dialect index
            stm.write(f"dialect_idx={ag.dialect_idx}\n")
            stm.write(f"component_id={ag.component}\n")

            patterns = ag.morphology.stem_alternate_pattern_stats()
            pp = ag.morphology.pattern_probability_mass
            for i, pat in enumerate(patterns):
                stm.write(
                    f"Pattern {i}:\t{pat}\t{pp[pat]:0.4f}\t{len(patterns[pat])}\n"
                )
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
                    " ".join(
                        [str(size), f"{ss.variation_probs[size]:0.4f}:"]
                        + [
                            syn.signature_to_string(s, add_one=False)
                            for s in ss.variation[size]
                        ]
                    )
                    + "\n"
                )


def _write_agent_adoption_stats(
    population, tick: int, agent_stats_dir: Path
) -> None:
    path = agent_stats_dir / "adoption_stats.tsv"
    if not path.exists():
        header = "\t".join(
            [
                "tick",
                "agent_id",
                "novel_candidates",
                "seen_candidates",
                "novel_adopted",
                "seen_adopted",
                "novel_p_eff_avg",
                "seen_p_eff_avg",
                "objective_j_before",
                "objective_j_after",
            ]
        )
        path.write_text(header + "\n")
    with path.open("a") as stm:
        for ag in population.agents:
            if not hasattr(ag, "pop_adoption_stats"):
                continue
            stats = ag.pop_adoption_stats()
            novel_candidates = int(stats.get("novel_candidates", 0))
            seen_candidates = int(stats.get("seen_candidates", 0))
            novel_adopted = int(stats.get("novel_adopted", 0))
            seen_adopted = int(stats.get("seen_adopted", 0))
            novel_sum = float(stats.get("novel_p_eff_sum", 0.0))
            seen_sum = float(stats.get("seen_p_eff_sum", 0.0))
            novel_avg = (
                novel_sum / novel_candidates if novel_candidates > 0 else float("nan")
            )
            seen_avg = seen_sum / seen_candidates if seen_candidates > 0 else float("nan")
            j_before = stats.get("objective_j_before")
            j_after = stats.get("objective_j_after")
            stm.write(
                "\t".join(
                    [
                        str(tick),
                        str(ag.idx),
                        str(novel_candidates),
                        str(seen_candidates),
                        str(novel_adopted),
                        str(seen_adopted),
                        f"{novel_avg:.6f}" if novel_avg == novel_avg else "nan",
                        f"{seen_avg:.6f}" if seen_avg == seen_avg else "nan",
                        f"{j_before:.6f}" if j_before is not None else "nan",
                        f"{j_after:.6f}" if j_after is not None else "nan",
                    ]
                )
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
    imgs = [
        ag.morphology.create_synonym_system().summary_image(prob_sort=True)
        for ag in population.agents
    ]
    height = max((img.height for img in imgs), default=None)
    syn.summary_image_table(imgs, height=height).save(
        morph_images_dir / f"all_agents_{tick:02d}.png"
    )


def _ensure_network_dirs(pop_stats_dir: Path):
    net_ent_dir = pop_stats_dir / "network_entropy"
    net_cmp_dir = pop_stats_dir / "network_complexity"
    net_ent_dir.mkdir(parents=True, exist_ok=True)
    net_cmp_dir.mkdir(parents=True, exist_ok=True)
    return net_ent_dir, net_cmp_dir


def _compute_network_scales(
    pop_stats_dir: Path, ent_vals: List[float], cmp_vals: List[float]
):
    scale_path = pop_stats_dir / "net_scale.json"
    if scale_path.exists():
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
    scale_path.write_text(
        _json.dumps(
            {
                "entropy": {"vmin": entropy_vmin, "vmax": entropy_vmax},
                "complexity": {"vmin": complexity_vmin, "vmax": complexity_vmax},
            }
        )
    )
    return entropy_vmin, entropy_vmax, complexity_vmin, complexity_vmax


def _append_wide_timeseries(
    tsv_path: Path, tick_val: int, row_map: Dict[str, float]
) -> None:
    """Append or rewrite a wide TSV with dynamic columns, backfilling zeros."""
    if not tsv_path.exists():
        cols = sorted(row_map.keys())
        header = "\t".join(["tick"] + cols)
        with tsv_path.open("w") as stm:
            stm.write(header + "\n")
            stm.write(
                "\t".join(
                    [str(tick_val)] + [f"{row_map.get(c, 0.0):.6f}" for c in cols]
                )
                + "\n"
            )
        return

    lines = tsv_path.read_text().splitlines()
    old_header = lines[0].split("\t")
    old_cols = old_header[1:]
    new_cols = sorted(set(old_cols) | set(row_map.keys()))
    if new_cols == old_cols:
        with tsv_path.open("a") as stm:
            stm.write(
                "\t".join(
                    [str(tick_val)] + [f"{row_map.get(c, 0.0):.6f}" for c in old_cols]
                )
                + "\n"
            )
    else:
        # Rewrite with expanded header; backfill zeros for prior rows
        prior_rows = []
        for ln in lines[1:]:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            t_prev = parts[0]
            vals = parts[1:]
            row_prev = {
                col: float(val) if val else 0.0 for col, val in zip(old_cols, vals)
            }
            prior_rows.append((t_prev, row_prev))
        with tsv_path.open("w") as stm:
            stm.write("\t".join(["tick"] + new_cols) + "\n")
            for t_prev, row_prev in prior_rows:
                stm.write(
                    "\t".join(
                        [t_prev] + [f"{row_prev.get(c, 0.0):.6f}" for c in new_cols]
                    )
                    + "\n"
                )
            stm.write(
                "\t".join(
                    [str(tick_val)] + [f"{row_map.get(c, 0.0):.6f}" for c in new_cols]
                )
                + "\n"
            )


def _write_signature_prevalence(population, pop_stats_dir: Path, tick: int) -> None:
    agent_count = max(1, len(population.agents))
    presence_counts: Dict[str, int] = {}
    for ag in population.agents:
        sig_counts = ag.morphology.compute_signature_statistics()  # Dict[tuple, int]
        for sig_tuple in sig_counts.keys():
            sig_key = syn.signature_to_string(sig_tuple, add_one=False)
            presence_counts[sig_key] = presence_counts.get(sig_key, 0) + 1
    sig_prev = {
        k: presence_counts[k] / float(agent_count) for k in presence_counts.keys()
    }
    _append_wide_timeseries(pop_stats_dir / "signature_prevalence.tsv", tick, sig_prev)


def _write_agent_turnover_tsv(tick: int, pop_stats_dir: Path, mentor_map: dict) -> None:
    path = pop_stats_dir / "agent_turnover.tsv"
    if not path.exists():
        path.write_text("tick\tagent_id\tmentors\n")
    with path.open("a") as stm:
        for agent_id in sorted(mentor_map.keys()):
            mentors = mentor_map[agent_id]
            stm.write(f"{tick}\t{agent_id}\t{','.join(str(m) for m in mentors)}\n")


def _write_turnover_to_detailed_stats(
    tick: int, detailed_dir: Path, mentor_map: dict, form_examples: dict
) -> None:
    detailed_dir.mkdir(parents=True, exist_ok=True)
    for agent_id in sorted(mentor_map.keys()):
        mentors = mentor_map[agent_id]
        detailed_path = detailed_dir / f"agent_{agent_id}.txt"
        with detailed_path.open("a") as stm:
            stm.write(f"--- Turnover at tick {tick} | mentors: {mentors} ---\n")
            examples = form_examples.get(agent_id, [])
            if examples:
                stm.write("  adopted from non-anchor mentors:\n")
                for stem, affix, anchor_form, learner_form in examples:
                    stm.write(f"    {stem}+{affix}: {anchor_form} -> {learner_form}\n")


def _write_network_frames(
    population, pop_stats_dir: Path, tick: int, pop_stats: dict
) -> None:
    net_ent_dir, net_cmp_dir = _ensure_network_dirs(pop_stats_dir)
    ent_by_agent = {}
    cmp_by_agent = {}
    for ag in population.agents:
        stats = ag.morphology.compute_morphology_statistics()
        ent_by_agent[ag.idx] = float(stats.get("stem_alternation_entropy", 0.0))
        cmp_by_agent[ag.idx] = float(stats.get("complexity", 0.0))
    fixed_scales = pop_stats.get("fixed_scales", None)
    if fixed_scales:
        entropy_vmin = float(fixed_scales["entropy"]["vmin"])
        entropy_vmax = float(fixed_scales["entropy"]["vmax"])
        complexity_vmin = float(fixed_scales["complexity"]["vmin"])
        complexity_vmax = float(fixed_scales["complexity"]["vmax"])
    else:
        entropy_vmin, entropy_vmax, complexity_vmin, complexity_vmax = (
            _compute_network_scales(
                pop_stats_dir, list(ent_by_agent.values()), list(cmp_by_agent.values())
            )
        )
    draw_network(
        population,
        ent_by_agent,
        "Agent entropy",
        net_ent_dir / f"net_entropy_{tick:02d}.png",
        cmap_name="plasma",
        vmin=entropy_vmin,
        vmax=entropy_vmax,
        tick=tick,
    )
    draw_network(
        population,
        cmp_by_agent,
        "Agent complexity",
        net_cmp_dir / f"net_complexity_{tick:02d}.png",
        cmap_name="viridis",
        vmin=complexity_vmin,
        vmax=complexity_vmax,
        tick=tick,
    )
