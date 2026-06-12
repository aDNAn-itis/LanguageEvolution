"""Generate AIHL evaluation jobs for a simulation sweep batch.

Reads the simulation manifest produced by generate_simulations.py, selects
3 distinct simulation seeds per (family, condition), and emits one shell script per AIHL
evaluation. Each script is self-contained: it extracts the
representative-agent lexicon(s) at --tick from the saved simulator snapshots
and then runs the assessor/critic dialogue.

The defaults reproduce the following AIHL configuration: 3 scored seeds per
condition, lexicons taken at tick 2000, gemini-2.5-flash assessor,
claude-sonnet-4 critic, 5 sampled lexemes per paradigm, 20 paradigms max.

Example (the full sweep batch, including the per-component
population-split jobs):
  python -m exploratory_experiments.jobs.generate_aihl \\
    --manifest exploratory_experiments/generated/jobs/simulations/manifest.jsonl \\
    --batch-dir exploratory_experiments/generated/jobs/aihl \\
    --population-split-components

Notes on score reproducibility:

  * Seed selection draws 3 distinct seeds per condition at random
    (deterministic for a given --selection-seed).
  * Extraction always passes --tick (default 2000) so every condition is scored
    at the same simulation point.
  * AIHL scores are LLM judgements: separate evaluations of the same lexicon
    produce scores from the same distribution, not identical values.
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
import stat
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]

COMPONENT_FAMILY = "population_split_component"


def _load_manifest(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _num_components(family: str, condition: str) -> int:
    """Expected number of centroid JSONLs (network components) for a run.

    All conditions produce one JSONL (single connected population) except
    population_split/components_N where N > 1.
    """
    if family == "population_split":
        try:
            return int(condition.rsplit("components_", 1)[-1])
        except (ValueError, IndexError):
            pass
    return 1


def _select_seeds_per_condition(
    entries: List[Dict], seeds_per_condition: int, selection_seed: int
) -> List[Dict]:
    """Randomly choose `seeds_per_condition` distinct seeds per condition.
    """
    groups: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for entry in entries:
        groups[(entry["family"], entry["condition"])].append(entry)

    rng = random.Random(selection_seed)
    selected: List[Dict] = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda e: int(e["seed"]))
        chosen = (
            rng.sample(group, seeds_per_condition)
            if len(group) > seeds_per_condition
            else group
        )
        selected.extend(sorted(chosen, key=lambda e: int(e["seed"])))
    return selected


def _select_seeds_from_existing(
    entries: List[Dict],
    seeds_per_condition: int,
    selection_seed: int,
    results_dir: Path,
) -> List[Dict]:
    """Prefer seeds whose AIHL result already exists under results_dir."""
    groups: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for entry in entries:
        groups[(entry["family"], entry["condition"])].append(entry)

    rng = random.Random(selection_seed)
    selected: List[Dict] = []
    for key in sorted(groups):
        family, condition = key
        group = sorted(groups[key], key=lambda e: int(e["seed"]))
        existing = [
            e
            for e in group
            if (
                results_dir
                / f"family={family}"
                / f"condition={condition}"
                / f"seed={e['seed']}"
                / "aihl"
                / "result.jsonl"
            ).exists()
        ]
        chosen = existing[:seeds_per_condition]
        remaining = [e for e in group if e not in chosen]
        if len(chosen) < seeds_per_condition and remaining:
            extra = min(seeds_per_condition - len(chosen), len(remaining))
            chosen = chosen + rng.sample(remaining, extra)
        selected.extend(sorted(chosen, key=lambda e: int(e["seed"])))
    return selected


def _required_key_checks(*models: str) -> List[str]:
    checks: List[str] = []
    providers = set()
    for model in models:
        if model.startswith("gemini"):
            providers.add("GEMINI_API_KEY")
        elif model.startswith("claude"):
            providers.add("ANTHROPIC_API_KEY")
        elif model.startswith("gpt"):
            providers.add("OPENAI_API_KEY")
    for env_var in sorted(providers):
        checks.append(f': "${{{env_var}:?{env_var} environment variable not set}}"')
    return checks


def _aihl_command(
    *,
    data_paths: List[str],
    output_path: str,
    args: argparse.Namespace,
) -> str:
    data_args = " ".join(shlex.quote(p) for p in data_paths)
    cmd = (
        f"{shlex.quote(args.python_bin)} -m AIHistoricalLinguist.aihl "
        f"--data {data_args} "
        f"--output {shlex.quote(output_path)} "
        f"--assessor {shlex.quote(args.assessor)} "
        f"--critic {shlex.quote(args.critic)} "
        f"--samples-per-paradigm {int(args.samples_per_paradigm)}"
    )
    if args.max_paradigms is not None:
        cmd += f" --max-paradigms {int(args.max_paradigms)}"
    if args.sampling_seed is not None:
        cmd += f" --sampling-seed {int(args.sampling_seed)}"
    return cmd


def _run_script_text(
    *,
    sim_run_dir: str,
    results_subdir: str,
    score_jsonl_indices: List[int],
    args: argparse.Namespace,
) -> str:
    """One self-contained AIHL job: extract lexicons at --tick, then score.

    `score_jsonl_indices` selects which extracted centroid_XX.jsonl files are
    passed to the scorer: all components together for dialect-comparison mode,
    or a single component for the standalone component jobs.
    """
    lex_out_dir = f"{results_subdir}/lexicons"
    aihl_out_dir = f"{results_subdir}/aihl"
    result_path = f"{aihl_out_dir}/result.jsonl"
    extractor = REPO_ROOT / "AIHistoricalLinguist" / "tools" / "lexicons_to_jsonl.py"
    data_paths = [f"{lex_out_dir}/centroid_{i:02d}.jsonl" for i in score_jsonl_indices]

    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(REPO_ROOT))}",
        'export PYTHONPATH="$PWD:$PWD/AIHistoricalLinguist${PYTHONPATH:+:$PYTHONPATH}"',
        *_required_key_checks(args.assessor, args.critic),
        "",
        f"if [ -s {shlex.quote(result_path)} ]; then",
        f"  echo skip: {shlex.quote(result_path)} already exists",
        "  exit 0",
        "fi",
        f"mkdir -p {shlex.quote(lex_out_dir)} {shlex.quote(aihl_out_dir)}",
        "",
        f"# Step 1: extract representative lexicon(s) at tick {int(args.tick)}",
        (
            f"{shlex.quote(args.python_bin)} {shlex.quote(str(extractor))} "
            f"--tick {int(args.tick)} "
            f"--lexdir {shlex.quote(f'{sim_run_dir}/agent_stats/lexicons')} "
            f"--jsonl {shlex.quote(f'{lex_out_dir}/centroid')}"
        ),
        "",
        "# Step 2: assessor/critic dialogue",
        _aihl_command(data_paths=data_paths, output_path=result_path, args=args),
    ]
    return "\n".join(lines) + "\n"


def _launcher_text(run_scripts: List[Path], description: str) -> str:
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(REPO_ROOT))}",
        "",
        f"# {len(run_scripts)} {description}, executed sequentially.",
        "# Completed jobs (non-empty result.jsonl) are skipped, so this is",
        "# safe to run again after interruptions.",
    ]
    for script in run_scripts:
        lines.append(f"bash {shlex.quote(str(script))}")
    return "\n".join(lines) + "\n"


def _collect_script_text(collect_jobs: List[Tuple[Path, Path]], python_bin: str) -> str:
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(REPO_ROOT))}",
    ]
    for manifest_path, output_path in collect_jobs:
        lines.append(
            f"{shlex.quote(python_bin)} -m exploratory_experiments.tables.collect_aihl_results "
            f"--manifest {shlex.quote(str(manifest_path))} "
            f"--output {shlex.quote(str(output_path))}"
        )
    return "\n".join(lines) + "\n"


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)


def _write_manifest(path: Path, rows: List[Dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate AIHL evaluation run scripts for a simulation batch."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to manifest.jsonl produced by generate_simulations.py.",
    )
    parser.add_argument(
        "--batch-dir",
        required=True,
        help="Output directory for generated scripts and manifests.",
    )
    parser.add_argument(
        "--results-dir",
        default="data/aihl",
        help="Root directory for AIHL outputs (default: data/aihl).",
    )
    parser.add_argument(
        "--seeds-per-condition",
        type=int,
        default=3,
        help="Number of distinct simulation seeds scored per condition (default: 3).",
    )
    parser.add_argument(
        "--selection-seed",
        type=int,
        default=42,
        help="RNG seed for the random per-condition seed draw (default: 42).",
    )
    parser.add_argument(
        "--seeds-from-existing",
        action="store_true",
        help="Instead of a random draw, select the simulation seeds that "
        "already have a result under --results-dir. Use this to build "
        "manifests for evaluations already present on disk (such as the "
        "published evaluation results) without scheduling new LLM calls. "
        "Conditions with no existing results fall back to the random draw.",
    )
    parser.add_argument(
        "--tick",
        type=int,
        default=2000,
        help="Simulator tick whose lexicon snapshots are scored (default: 2000).",
    )
    parser.add_argument(
        "--assessor",
        default="gemini-2.5-flash",
        help="Assessor LLM (default: gemini-2.5-flash).",
    )
    parser.add_argument(
        "--critic",
        default="claude-sonnet-4",
        help="Critic LLM (default: claude-sonnet-4).",
    )
    parser.add_argument(
        "--samples-per-paradigm",
        type=int,
        default=5,
        help="Lexemes sampled per paradigm class (default: 5).",
    )
    parser.add_argument(
        "--max-paradigms",
        type=int,
        default=20,
        help="Maximum number of paradigms shown to the LLM (default: 20).",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=None,
        help="Optional explicit AIHL lexeme-sampling seed.",
    )
    parser.add_argument(
        "--population-split-components",
        action="store_true",
        help="Also emit standalone jobs that score each population_split "
        "network component as its own single-dialect input.",
    )
    parser.add_argument(
        "--python",
        default="python3",
        dest="python_bin",
        help="Python interpreter used in generated scripts (default: python3).",
    )
    args = parser.parse_args()

    batch_dir = Path(args.batch_dir)
    scripts_dir = batch_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    entries = _load_manifest(Path(args.manifest))
    if args.seeds_from_existing:
        selected = _select_seeds_from_existing(
            entries,
            args.seeds_per_condition,
            args.selection_seed,
            Path(args.results_dir),
        )
    else:
        selected = _select_seeds_per_condition(
            entries, args.seeds_per_condition, args.selection_seed
        )

    # Main jobs: one AIHL evaluation per selected run. Multi-component runs
    # pass all component JSONLs together (dialect-comparison mode).
    run_scripts: List[Path] = []
    manifest_rows: List[Dict] = []
    for idx, entry in enumerate(selected):
        family = entry["family"]
        condition = entry["condition"]
        seed = entry["seed"]
        num_components = _num_components(family, condition)
        results_subdir = str(
            Path(args.results_dir)
            / f"family={family}"
            / f"condition={condition}"
            / f"seed={seed}"
        )
        script_path = scripts_dir / f"run_{idx:04d}.sh"
        _write_executable(
            script_path,
            _run_script_text(
                sim_run_dir=entry["run_dir"],
                results_subdir=results_subdir,
                score_jsonl_indices=list(range(num_components)),
                args=args,
            ),
        )
        run_scripts.append(script_path)
        manifest_rows.append(
            {
                "index": idx,
                "family": family,
                "condition": condition,
                "seed": seed,
                "simulation_seed": seed,
                "aihl_sampling_seed": args.sampling_seed if args.sampling_seed is not None else "",
                "repeat_index": "",
                "tick": int(args.tick),
                "num_dialects": num_components,
                "assessor": args.assessor,
                "critic": args.critic,
                "samples_per_paradigm": args.samples_per_paradigm,
                "max_paradigms": args.max_paradigms,
                "run_dir": entry["run_dir"],
                "results_dir": results_subdir,
                "aihl_result": f"{results_subdir}/aihl/result.jsonl",
                "run_script": str(script_path),
            }
        )

    manifest_path = batch_dir / "manifest.jsonl"
    _write_manifest(manifest_path, manifest_rows)
    _write_executable(
        scripts_dir / "launcher.sh", _launcher_text(run_scripts, "AIHL runs")
    )
    collect_jobs = [(manifest_path, batch_dir / "aihl_results_per_run.tsv")]

    # Standalone per-component jobs: each population_split component scored as
    # its own single-dialect input. The condition-level dialect-set scores
    # above cannot be decomposed into component scores post hoc.
    component_rows: List[Dict] = []
    if args.population_split_components:
        component_scripts: List[Path] = []
        split_entries = [e for e in selected if e["family"] == "population_split"]
        idx = 0
        for entry in split_entries:
            condition = entry["condition"]
            seed = entry["seed"]
            for component in range(_num_components("population_split", condition)):
                comp_condition = f"{condition}_component_{component}"
                results_subdir = str(
                    Path(args.results_dir)
                    / f"family={COMPONENT_FAMILY}"
                    / f"condition={comp_condition}"
                    / f"seed={seed}"
                )
                script_path = scripts_dir / f"component_run_{idx:04d}.sh"
                _write_executable(
                    script_path,
                    _run_script_text(
                        sim_run_dir=entry["run_dir"],
                        results_subdir=results_subdir,
                        score_jsonl_indices=[component],
                        args=args,
                    ),
                )
                component_scripts.append(script_path)
                component_rows.append(
                    {
                        "index": idx,
                        "family": COMPONENT_FAMILY,
                        "condition": comp_condition,
                        "seed": seed,
                        "simulation_seed": seed,
                        "aihl_sampling_seed": args.sampling_seed if args.sampling_seed is not None else "",
                        "repeat_index": "",
                        "tick": int(args.tick),
                        "source_family": "population_split",
                        "source_condition": condition,
                        "component_index": component,
                        "num_dialects": 1,
                        "assessor": args.assessor,
                        "critic": args.critic,
                        "samples_per_paradigm": args.samples_per_paradigm,
                        "max_paradigms": args.max_paradigms,
                        "run_dir": entry["run_dir"],
                        "results_dir": results_subdir,
                        "aihl_result": f"{results_subdir}/aihl/result.jsonl",
                        "run_script": str(script_path),
                    }
                )
                idx += 1

        components_manifest_path = batch_dir / "components_manifest.jsonl"
        _write_manifest(components_manifest_path, component_rows)
        _write_executable(
            scripts_dir / "components_launcher.sh",
            _launcher_text(component_scripts, "standalone component AIHL runs"),
        )
        collect_jobs.append(
            (
                components_manifest_path,
                batch_dir / "aihl_population_split_components_per_run.tsv",
            )
        )

    _write_executable(
        scripts_dir / "collect_results.sh",
        _collect_script_text(collect_jobs, args.python_bin),
    )

    summary = {
        "batch_dir": str(batch_dir),
        "source_manifest": str(args.manifest),
        "num_main_jobs": len(manifest_rows),
        "num_component_jobs": len(component_rows),
        "seeds_per_condition": args.seeds_per_condition,
        "selection_seed": args.selection_seed,
        "tick": args.tick,
        "assessor": args.assessor,
        "critic": args.critic,
        "samples_per_paradigm": args.samples_per_paradigm,
        "max_paradigms": args.max_paradigms,
        "sampling_seed": args.sampling_seed,
        "selected_seeds": {
            f"{family}/{condition}": sorted(
                int(e["seed"])
                for e in selected
                if e["family"] == family and e["condition"] == condition
            )
            for family, condition in sorted(
                {(e["family"], e["condition"]) for e in selected}
            )
        },
    }
    (batch_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Generated {len(manifest_rows)} AIHL run scripts -> {scripts_dir}")
    if component_rows:
        print(f"Generated {len(component_rows)} standalone component scripts")
    print(f"Run all:         bash {scripts_dir / 'launcher.sh'}")
    if component_rows:
        print(f"Run components:  bash {scripts_dir / 'components_launcher.sh'}")
    print(f"Collect results: bash {scripts_dir / 'collect_results.sh'}")


if __name__ == "__main__":
    main()
