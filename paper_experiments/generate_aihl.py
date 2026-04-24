"""Generate AIHL evaluation scripts for paper experiment runs.

Reads the simulation manifest produced by generate.py, picks one randomly
selected seed per (family, condition), and emits a sequential shell script
for each AIHL run (lexicon extraction → assessor/critic dialogue).

Example:
  python -m paper_experiments.generate_aihl \\
    --manifest paper_experiments/generated/default/manifest.jsonl \\
    --batch-dir paper_experiments/generated/aihl \\
    --results-dir data/paper_aihl_results \\
    --seed 42 \\
    --assessor gemini-2.5-flash \\
    --critic gemini-2.5-flash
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


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_manifest(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _num_components(family: str, condition: str) -> int:
    """Return the expected number of JSONL dialect files for this condition.

    All conditions produce one JSONL (single connected population) except
    population_split/components_N where N > 1.
    """
    if family == "population_split":
        try:
            return int(condition.rsplit("components_", 1)[-1])
        except (ValueError, IndexError):
            pass
    return 1


def _run_script_text(
    *,
    run_dir: str,
    results_subdir: str,
    num_jsonls: int,
    assessor: str,
    critic: str,
    python_bin: str,
    samples_per_paradigm: int = 4,
    max_paradigms: Optional[int] = None,
) -> str:
    repo_q = shlex.quote(str(REPO_ROOT))
    lexdir_q = shlex.quote(f"{run_dir}/agent_stats/lexicons")
    lex_out_dir = f"{results_subdir}/lexicons"
    aihl_out_dir = f"{results_subdir}/aihl"
    jsonl_base_q = shlex.quote(f"{lex_out_dir}/centroid")
    aihl_result_q = shlex.quote(f"{aihl_out_dir}/result.jsonl")
    python_q = shlex.quote(python_bin)
    assessor_q = shlex.quote(assessor)
    critic_q = shlex.quote(critic)
    lexicons_script_q = shlex.quote(
        str(REPO_ROOT / "NewAIHistoricalLinguist" / "tools" / "lexicons_to_jsonl.py")
    )

    data_args = " ".join(
        shlex.quote(f"{lex_out_dir}/centroid_{i:02d}.jsonl")
        for i in range(num_jsonls)
    )

    aihl_cmd = (
        f"{python_q} -m NewAIHistoricalLinguist.aihl "
        f"--data {data_args} "
        f"--output {aihl_result_q} "
        f"--assessor {assessor_q} "
        f"--critic {critic_q} "
        f"--samples-per-paradigm {samples_per_paradigm}"
    )
    if max_paradigms is not None:
        aihl_cmd += f" --max-paradigms {max_paradigms}"

    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"cd {repo_q}",
        "export PYTHONPATH=\"$PWD:$PWD/NewAIHistoricalLinguist${PYTHONPATH:+:$PYTHONPATH}\"",
        f"mkdir -p {shlex.quote(lex_out_dir)} {shlex.quote(aihl_out_dir)}",
        "",
        "# Step 1: extract centroid lexicon(s)",
        (
            f"{python_q} {lexicons_script_q} "
            f"--lexdir {lexdir_q} --jsonl {jsonl_base_q}"
        ),
        "",
        "# Step 2: AIHL evaluation",
        aihl_cmd,
    ]
    return "\n".join(lines) + "\n"


def _launcher_text(run_scripts: List[Path]) -> str:
    repo_q = shlex.quote(str(REPO_ROOT))
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"cd {repo_q}",
        "",
        f"# {len(run_scripts)} AIHL runs, executed sequentially.",
        "# To run a single job for testing: bash scripts/run_0000.sh",
    ]
    for script in run_scripts:
        lines.append(f"bash {shlex.quote(str(script))}")
    return "\n".join(lines) + "\n"


def _collect_script_text(manifest_path: Path, output_path: Path) -> str:
    repo_q = shlex.quote(str(REPO_ROOT))
    manifest_q = shlex.quote(str(manifest_path))
    output_q = shlex.quote(str(output_path))
    return (
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        f"cd {repo_q}\n"
        f"python3 -m paper_experiments.collect_aihl_results "
        f"--manifest {manifest_q} --output {output_q}\n"
    )


def _select_one_per_condition(
    entries: List[Dict], seed: int
) -> List[Dict]:
    """Pick one entry per (family, condition) group, deterministically."""
    groups: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for entry in entries:
        key = (entry["family"], entry["condition"])
        groups[key].append(entry)

    rng = random.Random(seed)
    selected: List[Dict] = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda e: e["seed"])
        selected.append(rng.choice(group))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate AIHL evaluation run scripts for paper experiments."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to manifest.jsonl produced by generate.py.",
    )
    parser.add_argument(
        "--batch-dir",
        required=True,
        help="Output directory for generated scripts and manifests.",
    )
    parser.add_argument(
        "--results-dir",
        default="data/paper_aihl_results",
        help="Root directory where AIHL results will be written (default: data/paper_aihl_results).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for selecting one simulation seed per condition (default: 42).",
    )
    parser.add_argument(
        "--assessor",
        default="gemini-2.5-flash",
        help="Model name for the assessor LLM (default: gemini-2.5-flash).",
    )
    parser.add_argument(
        "--critic",
        default="gemini-2.5-flash",
        help="Model name for the critic LLM (default: gemini-2.5-flash).",
    )
    parser.add_argument(
        "--python",
        default="python3",
        dest="python_bin",
        help="Python interpreter to use in generated scripts (default: python3).",
    )
    parser.add_argument(
        "--samples-per-paradigm",
        type=int,
        default=4,
        help="Number of lexemes sampled per paradigm class (default: 4).",
    )
    parser.add_argument(
        "--max-paradigms",
        type=int,
        default=None,
        help="Maximum number of paradigms shown to the LLM; uses most frequent (default: all).",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    batch_dir = Path(args.batch_dir)
    results_dir = Path(args.results_dir)
    scripts_dir = batch_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    entries = _load_manifest(manifest_path)
    selected = _select_one_per_condition(entries, args.seed)

    run_scripts: List[Path] = []
    aihl_manifest: List[Dict] = []

    for idx, entry in enumerate(selected):
        family = entry["family"]
        condition = entry["condition"]
        seed = entry["seed"]
        run_dir = entry["run_dir"]
        num_jsonls = _num_components(family, condition)
        results_subdir = str(
            results_dir / f"family={family}" / f"condition={condition}" / f"seed={seed}"
        )

        script_text = _run_script_text(
            run_dir=run_dir,
            results_subdir=results_subdir,
            num_jsonls=num_jsonls,
            assessor=args.assessor,
            critic=args.critic,
            python_bin=args.python_bin,
            samples_per_paradigm=args.samples_per_paradigm,
            max_paradigms=args.max_paradigms,
        )
        script_path = scripts_dir / f"run_{idx:04d}.sh"
        script_path.write_text(script_text)
        script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
        run_scripts.append(script_path)

        aihl_manifest.append({
            "index": idx,
            "family": family,
            "condition": condition,
            "seed": seed,
            "run_dir": run_dir,
            "results_dir": results_subdir,
            "aihl_result": f"{results_subdir}/aihl/result.jsonl",
            "num_dialects": num_jsonls,
            "assessor": args.assessor,
            "critic": args.critic,
            "samples_per_paradigm": args.samples_per_paradigm,
            "max_paradigms": args.max_paradigms,
            "run_script": str(script_path),
        })

    # Launcher (sequential)
    launcher_path = scripts_dir / "launcher.sh"
    launcher_path.write_text(_launcher_text(run_scripts))
    launcher_path.chmod(launcher_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    # Collect-results convenience script
    aihl_manifest_path = batch_dir / "manifest.jsonl"
    results_tsv_path = batch_dir / "results.tsv"
    collect_path = scripts_dir / "collect_results.sh"
    collect_path.write_text(_collect_script_text(aihl_manifest_path, results_tsv_path))
    collect_path.chmod(collect_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    # AIHL manifest
    with aihl_manifest_path.open("w") as f:
        for row in aihl_manifest:
            f.write(json.dumps(row) + "\n")

    # Batch summary
    summary = {
        "batch_dir": str(batch_dir),
        "source_manifest": str(manifest_path),
        "manifest_path": str(aihl_manifest_path),
        "launcher_path": str(launcher_path),
        "collect_results_path": str(collect_path),
        "num_conditions": len(selected),
        "assessor": args.assessor,
        "critic": args.critic,
        "samples_per_paradigm": args.samples_per_paradigm,
        "max_paradigms": args.max_paradigms,
        "seed": args.seed,
    }
    (batch_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Generated {len(selected)} AIHL run scripts → {scripts_dir}")
    print(f"Run all (sequential):  bash {launcher_path}")
    print(f"Run one (for testing): bash {run_scripts[0]}")
    print(f"Collect results:       bash {collect_path}")


if __name__ == "__main__":
    main()
