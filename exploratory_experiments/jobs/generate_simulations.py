"""Generate cluster-launchable sweep configs and sbatch scripts.

The defaults generate the full experiment sweep
(14 condition families x 5 seeds), writing run data to data/simulations/:

  python -m exploratory_experiments.jobs.generate_simulations

Each batch directory receives per-run YAML configs, per-run shell scripts,
sbatch meta-scripts, a `scripts/launcher.sh` that submits everything, a
`manifest.jsonl` describing every run, and a `scripts/collect_results.sh`
that builds the simulator-metrics results TSV once the runs finish.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]

# The 14 condition families of the sweep.
DEFAULT_FAMILIES = (
    "population_size",
    "utterance_length",
    "topology",
    "population_split",
    "compression",
    "compression_threshold",
    "adoption_method",
    "bernoulli_probability",
    "bernoulli_novelty",
    "form_targeting",
    "cascade_targeting",
    "birth_death",
    "dialect_variation",
    "affix_inventory",
)

DEFAULT_OTHER_STEM_TEMPLATES = [
    "S_V",
    "S_VC",
    "S_CVC",
    "S_CVCCVC",
    "S_CVCVC",
    "S_CVCVCj",
    "S_CVCCVCj",
    "S_CVCCV",
]

DEFAULT_AFFIX_LIST = ["o", "as", "at", "'emus", "'etis", "unt"]

DEFAULT_INITIAL_RULES = [
    "Deaccent",
    "IambicReversal",
    "Fronting",
    "Fortition",
    "LatinVowelAssimilation",
    "VowelDeletion",
    "ReduceVowelAfterNonAccent",
]


@dataclass(frozen=True)
class Condition:
    family: str
    label: str
    overrides: Dict[str, Any]
    description: str = ""


@dataclass(frozen=True)
class RunSpec:
    family: str
    label: str
    seed: int
    config: Dict[str, Any]
    relative_data_dir: str
    description: str


def _parse_csv_ints(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parse_csv_floats(value: str) -> List[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _parse_csv_strings(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _deep_merge(base: Any, override: Any) -> Any:
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _slug(text: str) -> str:
    chars: List[str] = []
    for ch in text:
        if ch.isalnum():
            chars.append(ch.lower())
        else:
            chars.append("_")
    slug = "".join(chars)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def _format_float_tag(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return _slug(text.replace("-", "neg_"))


def _target_degree_p(target_degree: float, n_agents: int) -> float:
    if n_agents <= 1:
        return 0.0
    return max(0.0, min(1.0, float(target_degree) / float(n_agents - 1)))


def _baseline_config(args: argparse.Namespace, seed: int) -> Dict[str, Any]:
    return {
        "seed": int(seed),
        "language": {
            "stems": {
                "count": int(args.stem_count),
                "template": args.stem_template,
                "other_templates": list(DEFAULT_OTHER_STEM_TEMPLATES),
            },
            "affixes": {
                "count": int(args.affix_count),
                "template": args.affix_template,
                "explicit_list": list(DEFAULT_AFFIX_LIST),
                "split_among_agents": True,
            },
            "dialect_different_stems": int(args.dialect_different_stems),
            "dialects": int(args.dialects),
            "phonology": {
                "rules": list(DEFAULT_INITIAL_RULES),
            },
        },
        "agent": {
            "adoption_policy": {
                "method": "bernoulli",
                "p": float(args.base_adoption_p),
            },
            "compression_policy": {
                "method": "drastic",
                "thresh": float(args.base_compression_thresh),
            },
            "compression_interval": int(args.compression_interval),
            "compression_start": int(args.compression_start),
            "contact_policy": {
                "method": "broadcast",
            },
        },
        "population": {
            "num_agents": int(args.base_num_agents),
            "utterance_length": int(args.base_utterance_length),
            "network": {
                "kind": "scale_free",
            },
            "cache_params": {
                "enabled": True,
                "include_seed": True,
                "dir": "data/_cache_populations",
            },
        },
        "simulation": {
            "iterations": int(args.iterations),
            "scheduler": {
                "kind": "sync",
            },
            "events": [],
        },
        "output": {
            "log_frequency": int(args.log_frequency),
            "data_dir": "simulations",
            "overwrite_output_dir": True,
            "agent_stats": {
                "detailed_stats": False,
                "lexicons": True,
                "signatures": False,
                "images": False,
            },
            "pop_stats": {
                "write_timeseries": True,
                "morph_frames": False,
                "signature_prevalence": True,
                "network_frames": False,
            },
            "summary_stats": {
                "finalise_plots": True,
                "gifs": {
                    "build_during_run": False,
                    "build_at_end": False,
                },
            },
        },
    }


def _population_size_conditions(args: argparse.Namespace) -> List[Condition]:
    conditions: List[Condition] = []
    m_val = max(1, int(round(float(args.target_degree) / 2.0)))
    for n_agents in _parse_csv_ints(args.n_values):
        iterations = max(int(args.iterations), int(args.iterations_per_agent) * n_agents)
        conditions.append(
            Condition(
                family="population_size",
                label=f"n_{n_agents}",
                overrides={
                    "population": {
                        "num_agents": n_agents,
                        "network": {
                            "kind": "scale_free",
                            "kind_params": {"m": m_val},
                        },
                    },
                    "simulation": {
                        "iterations": iterations,
                    },
                },
                description=f"Population size N = {n_agents}.",
            )
        )
    return conditions


def _utterance_conditions(args: argparse.Namespace) -> List[Condition]:
    return [
        Condition(
            family="utterance_length",
            label=f"u_{utterance_length}",
            overrides={"population": {"utterance_length": utterance_length}},
            description=f"Utterance length = {utterance_length}.",
        )
        for utterance_length in _parse_csv_ints(args.utterance_values)
    ]


def _topology_conditions(args: argparse.Namespace) -> List[Condition]:
    n_agents = int(args.base_num_agents)
    target_degree = float(args.target_degree)
    er_p = _target_degree_p(target_degree, n_agents)
    scale_free_m = max(1, int(round(target_degree / 2.0)))
    log_normal_mu = float(args.log_normal_mu)
    log_normal_sigma = float(args.log_normal_sigma)
    return [
        Condition(
            family="topology",
            label="complete",
            overrides={"population": {"network": {"kind": "complete"}}},
            description="Complete graph.",
        ),
        Condition(
            family="topology",
            label=f"erdos_renyi_p_{_format_float_tag(er_p)}",
            overrides={
                "population": {
                    "network": {
                        "kind": "erdos_renyi",
                        "kind_params": {"p": er_p},
                    }
                }
            },
            description=f"Erdos-Renyi with p = {er_p:.4f}.",
        ),
        Condition(
            family="topology",
            label=f"scale_free_m_{scale_free_m}",
            overrides={
                "population": {
                    "network": {
                        "kind": "scale_free",
                        "kind_params": {"m": scale_free_m},
                    }
                }
            },
            description=f"Scale-free with m = {scale_free_m}.",
        ),
        Condition(
            family="topology",
            label=f"log_normal_mu_{_format_float_tag(log_normal_mu)}_sigma_{_format_float_tag(log_normal_sigma)}",
            overrides={
                "population": {
                    "network": {
                        "kind": "log_normal",
                        "kind_params": {
                            "mu": log_normal_mu,
                            "sigma": log_normal_sigma,
                        },
                    }
                }
            },
            description=f"Log-normal with mu = {log_normal_mu:.3f}, sigma = {log_normal_sigma:.3f}.",
        ),
    ]


def _compression_conditions(args: argparse.Namespace) -> List[Condition]:
    return [
        Condition(
            family="compression",
            label="none",
            overrides={"agent": {"compression_policy": {"method": "none"}}},
            description="No compression.",
        ),
        Condition(
            family="compression",
            label=f"drastic_thresh_{_format_float_tag(float(args.base_compression_thresh))}",
            overrides={
                "agent": {
                    "compression_policy": {
                        "method": "drastic",
                        "thresh": float(args.base_compression_thresh),
                    }
                }
            },
            description="Drastic compression baseline.",
        ),
        Condition(
            family="compression",
            label="snap_to_shape_r_0_2_thresh_0_7",
            overrides={
                "agent": {
                    "compression_policy": {
                        "method": "snap_to_shape",
                        "r": 0.2,
                        "thresh": 0.7,
                    }
                }
            },
            description="Snap-to-shape compression.",
        ),
    ]


def _compression_threshold_conditions(args: argparse.Namespace) -> List[Condition]:
    conditions: List[Condition] = []
    for thresh in _parse_csv_floats(args.compression_thresh_values):
        conditions.append(
            Condition(
                family="compression_threshold",
                label=f"drastic_thresh_{_format_float_tag(thresh)}",
                overrides={
                    "agent": {
                        "compression_policy": {
                            "method": "drastic",
                            "thresh": float(thresh),
                        }
                    }
                },
                description=f"Drastic compression with thresh = {thresh:.3f}.",
            )
        )
    return conditions


def _adoption_conditions(args: argparse.Namespace) -> List[Condition]:
    p_val = float(args.base_adoption_p)
    return [
        Condition(
            family="adoption_method",
            label="bernoulli",
            overrides={"agent": {"adoption_policy": {"method": "bernoulli", "p": p_val}}},
            description="Bernoulli adoption.",
        ),
        Condition(
            family="adoption_method",
            label="degree",
            overrides={"agent": {"adoption_policy": {"method": "degree", "p": p_val}}},
            description="Degree-scaled adoption.",
        ),
        Condition(
            family="adoption_method",
            label="cumulative",
            overrides={
                "agent": {
                    "adoption_policy": {
                        "method": "cumulative",
                        "combine": "argmax",
                        "weight": "uniform",
                    }
                }
            },
            description="Cumulative adoption with argmax winner selection.",
        ),
    ]


def _bernoulli_probability_conditions(args: argparse.Namespace) -> List[Condition]:
    conditions: List[Condition] = []
    for p_val in _parse_csv_floats(args.bernoulli_p_values):
        conditions.append(
            Condition(
                family="bernoulli_probability",
                label=f"p_{_format_float_tag(p_val)}",
                overrides={"agent": {"adoption_policy": {"method": "bernoulli", "p": p_val}}},
                description=f"Bernoulli adoption with p = {p_val:.4f}.",
            )
        )
    return conditions


def _bernoulli_novelty_conditions(args: argparse.Namespace) -> List[Condition]:
    conditions: List[Condition] = []
    p_val = float(args.base_adoption_p)
    for novelty in _parse_csv_floats(args.bernoulli_novelty_values):
        conditions.append(
            Condition(
                family="bernoulli_novelty",
                label=f"novelty_{_format_float_tag(novelty)}",
                overrides={
                    "agent": {
                        "adoption_policy": {
                            "method": "bernoulli",
                            "p": p_val,
                            "novelty": float(novelty),
                        }
                    }
                },
                description=f"Bernoulli adoption with novelty bias = {novelty:.3f}.",
            )
        )
    return conditions


def _form_targeting_conditions(args: argparse.Namespace) -> List[Condition]:
    p_val = float(args.base_adoption_p)
    return [
        Condition(
            family="form_targeting",
            label="cell_only",
            overrides={
                "agent": {
                    "adoption_policy": {
                        "method": "bernoulli",
                        "p": p_val,
                        "stem_form_is_target": False,
                        "affix_form_is_target": False,
                    }
                }
            },
            description="Bernoulli adoption updates only the heard cell.",
        ),
        Condition(
            family="form_targeting",
            label="stem_target",
            overrides={
                "agent": {
                    "adoption_policy": {
                        "method": "bernoulli",
                        "p": p_val,
                        "stem_form_is_target": True,
                        "affix_form_is_target": False,
                    }
                }
            },
            description="Bernoulli adoption treats the stem as the target and propagates within a row.",
        ),
        Condition(
            family="form_targeting",
            label="affix_target",
            overrides={
                "agent": {
                    "adoption_policy": {
                        "method": "bernoulli",
                        "p": p_val,
                        "stem_form_is_target": False,
                        "affix_form_is_target": True,
                    }
                }
            },
            description="Bernoulli adoption treats the affix as the target and propagates within a column.",
        ),
    ]


def _population_split_conditions(args: argparse.Namespace) -> List[Condition]:
    conditions: List[Condition] = []
    m_val = max(1, int(round(float(args.target_degree) / 2.0)))
    for num_components in _parse_csv_ints(args.split_component_values):
        conditions.append(
            Condition(
                family="population_split",
                label=f"components_{num_components}",
                overrides={
                    "population": {
                        "network": {
                            "kind": "scale_free",
                            "num_components": int(num_components),
                            "kind_params": {"m": m_val},
                        }
                    }
                },
                description=f"Scale-free population with {num_components} disconnected component(s).",
            )
        )
    return conditions


def _cascade_event(
    args: argparse.Namespace,
    *,
    agent_selection: str,
    selection_params: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "cascade_rules": _parse_csv_strings(args.cascade_rules),
        "agent_selection": agent_selection,
        "cumulative": True,
    }
    if selection_params:
        params["selection_params"] = dict(selection_params)
    return {
        "tick": int(args.cascade_tick),
        "type": "cascade",
        "params": params,
    }


def _cascade_conditions(args: argparse.Namespace) -> List[Condition]:
    component_network = {
        "kind": "scale_free",
        "num_components": 2,
        "kind_params": {"m": max(1, int(round(float(args.target_degree) / 2.0)))},
    }
    cascade_iterations = max(int(args.iterations), int(args.cascade_tick) + int(args.post_cascade_ticks))
    fraction = float(args.cascade_fraction)
    base_override = {
        "population": {"network": component_network},
        "simulation": {"iterations": cascade_iterations},
    }
    conditions = [
        Condition(
            family="cascade_targeting",
            label="all",
            overrides=_deep_merge(base_override, {"simulation": {"events": [_cascade_event(args, agent_selection="all")]}}),
            description="Cascade given to all agents.",
        ),
        Condition(
            family="cascade_targeting",
            label=f"random_frac_{_format_float_tag(fraction)}",
            overrides=_deep_merge(
                base_override,
                {
                    "simulation": {
                        "events": [
                            _cascade_event(
                                args,
                                agent_selection="random",
                                selection_params={"fraction": fraction},
                            )
                        ]
                    }
                },
            ),
            description=f"Cascade given to a random fraction {fraction:.2f}.",
        ),
        Condition(
            family="cascade_targeting",
            label=f"degree_high_frac_{_format_float_tag(fraction)}",
            overrides=_deep_merge(
                base_override,
                {
                    "simulation": {
                        "events": [
                            _cascade_event(
                                args,
                                agent_selection="degree_high",
                                selection_params={"fraction": fraction},
                            )
                        ]
                    }
                },
            ),
            description=f"Cascade given to high-degree fraction {fraction:.2f}.",
        ),
        Condition(
            family="cascade_targeting",
            label=f"degree_low_frac_{_format_float_tag(fraction)}",
            overrides=_deep_merge(
                base_override,
                {
                    "simulation": {
                        "events": [
                            _cascade_event(
                                args,
                                agent_selection="degree_low",
                                selection_params={"fraction": fraction},
                            )
                        ]
                    }
                },
            ),
            description=f"Cascade given to low-degree fraction {fraction:.2f}.",
        ),
        Condition(
            family="cascade_targeting",
            label="component_0",
            overrides=_deep_merge(
                base_override,
                {
                    "simulation": {
                        "events": [
                            _cascade_event(
                                args,
                                agent_selection="component",
                                selection_params={"component_id": 0},
                            )
                        ]
                    }
                },
            ),
            description="Cascade given only to component 0.",
        ),
    ]
    return conditions


def _birth_death_override(
    *,
    ticks_per_generation: int,
    persistence: str,
) -> Dict[str, Any]:
    network_cfg: Dict[str, Any] = {
        "persistence": str(persistence),
    }
    if str(persistence).lower() == "nonpersistent":
        network_cfg["rebuild_type"] = "scale_free"
    return {
        "ilm": {
            "ticks_per_generation": int(ticks_per_generation),
            "mentorship": {
                "mode": "connected",
                "mix": "per_form",
                "track_form_changes": False,
            },
            "network": network_cfg,
        }
    }


def _birth_death_conditions(args: argparse.Namespace) -> List[Condition]:
    conditions: List[Condition] = [
        Condition(
            family="birth_death",
            label="none",
            overrides={},
            description="No turnover; baseline population persists for the full run.",
        )
    ]
    for ticks_per_generation in _parse_csv_ints(args.birth_death_persistent_generation_values):
        conditions.append(
            Condition(
                family="birth_death",
                label=f"persistent_gen_{ticks_per_generation}",
                overrides=_birth_death_override(
                    ticks_per_generation=int(ticks_per_generation),
                    persistence="persistent",
                ),
                description=(
                    f"Persistent turnover every {ticks_per_generation} ticks with connected mentors."
                ),
            )
        )
    for ticks_per_generation in _parse_csv_ints(args.birth_death_nonpersistent_generation_values):
        conditions.append(
            Condition(
                family="birth_death",
                label=f"nonpersistent_gen_{ticks_per_generation}",
                overrides=_birth_death_override(
                    ticks_per_generation=int(ticks_per_generation),
                    persistence="nonpersistent",
                ),
                description=(
                    f"Nonpersistent turnover every {ticks_per_generation} ticks with connected mentors."
                ),
            )
        )
    return conditions


def _dialect_variation_conditions(args: argparse.Namespace) -> List[Condition]:
    conditions: List[Condition] = []
    for diff_stems in _parse_csv_ints(args.dialect_different_stems_values):
        conditions.append(
            Condition(
                family="dialect_variation",
                label=f"different_stems_{diff_stems}",
                overrides={
                    "language": {
                        "dialect_different_stems": int(diff_stems),
                    }
                },
                description=(
                    f"Dialect variation with {diff_stems} differing stems per dialect."
                ),
            )
        )
    return conditions


def _affix_inventory_conditions(args: argparse.Namespace) -> List[Condition]:
    count = int(args.random_affix_count)
    return [
        Condition(
            family="affix_inventory",
            label=f"random_{count}",
            overrides={
                "language": {
                    "affixes": {
                        "random_explicit_count": count,
                    }
                }
            },
            description=(
                f"Randomly generated affix inventory with {count} affixes "
                "instead of the fixed Latin-based list."
            ),
        )
    ]


def _random_explicit_affixes(*, template: str, count: int, seed: int) -> List[str]:
    import random

    from core.lexicon.lexicon import Lexicon
    from core.lexicon.templates import TEMPLATES

    state = random.getstate()
    try:
        # Fixed seed namespace; changing this literal changes the sampled
        # inventories and therefore the generated experiment configs.
        random.seed(f"paper_affix_inventory:{template}:{count}:{seed}")
        lexicon = Lexicon(template=TEMPLATES[template], length_balance=True)
        affixes: List[str] = []
        for form in lexicon.forms:
            if form in affixes:
                continue
            affixes.append(form)
            if len(affixes) == count:
                return affixes
    finally:
        random.setstate(state)
    raise ValueError(
        f"Affix template {template!r} yielded fewer than {count} unique forms."
    )


def _materialize_seed_specific_overrides(config: Dict[str, Any], seed: int) -> None:
    affixes = config.get("language", {}).get("affixes", {})
    random_explicit_count = affixes.pop("random_explicit_count", None)
    if random_explicit_count is None:
        return
    affixes["explicit_list"] = _random_explicit_affixes(
        template=str(affixes["template"]),
        count=int(random_explicit_count),
        seed=int(seed),
    )


def build_conditions(args: argparse.Namespace) -> List[Condition]:
    family_map = {
        "population_size": lambda: _population_size_conditions(args),
        "utterance_length": lambda: _utterance_conditions(args),
        "topology": lambda: _topology_conditions(args),
        "population_split": lambda: _population_split_conditions(args),
        "compression": lambda: _compression_conditions(args),
        "compression_threshold": lambda: _compression_threshold_conditions(args),
        "adoption_method": lambda: _adoption_conditions(args),
        "bernoulli_probability": lambda: _bernoulli_probability_conditions(args),
        "bernoulli_novelty": lambda: _bernoulli_novelty_conditions(args),
        "form_targeting": lambda: _form_targeting_conditions(args),
        "cascade_targeting": lambda: _cascade_conditions(args),
        "birth_death": lambda: _birth_death_conditions(args),
        "dialect_variation": lambda: _dialect_variation_conditions(args),
        "affix_inventory": lambda: _affix_inventory_conditions(args),
    }
    requested = []
    for family in _parse_csv_strings(args.families):
        if family not in family_map:
            raise ValueError(
                f"Unknown family '{family}'. Available: {sorted(family_map)}"
            )
        requested.extend(family_map[family]())
    return requested


def _relative_data_dir(data_dir: str, family: str, label: str, seed: int) -> str:
    return f"{data_dir}/family={_slug(family)}/condition={_slug(label)}/seed={seed:04d}"


def _run_specs(args: argparse.Namespace) -> List[RunSpec]:
    specs: List[RunSpec] = []
    conditions = build_conditions(args)
    seeds = [int(args.seed_start) + idx for idx in range(int(args.num_seeds))]
    for condition in conditions:
        for seed in seeds:
            config = _deep_merge(_baseline_config(args, seed), condition.overrides)
            _materialize_seed_specific_overrides(config, seed)
            relative_data_dir = _relative_data_dir(args.data_dir, condition.family, condition.label, seed)
            config["output"]["data_dir"] = relative_data_dir
            specs.append(
                RunSpec(
                    family=condition.family,
                    label=condition.label,
                    seed=seed,
                    config=config,
                    relative_data_dir=relative_data_dir,
                    description=condition.description,
                )
            )
    return specs


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stm:
        yaml.safe_dump(
            payload,
            stm,
            sort_keys=False,
            default_flow_style=False,
        )


def _run_script_text(
    *,
    config_path: Path,
    relative_data_dir: str,
    summarize: bool,
    python_bin: str,
) -> str:
    cfg_q = shlex.quote(str(config_path))
    repo_q = shlex.quote(str(REPO_ROOT))
    python_q = shlex.quote(python_bin)
    run_dir_q = shlex.quote(f"data/{relative_data_dir}")
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"cd {repo_q}",
        f'{python_q} run.py {cfg_q}',
    ]
    if summarize:
        out_q = shlex.quote(f"data/{relative_data_dir}/summary_stats/basic_behaviour_summary.tsv")
        lines.append(
            f"{python_q} -m analysis.basic_behaviour_summary --run-dir {run_dir_q} --output {out_q}"
        )
    return "\n".join(lines) + "\n"


def _meta_script_text(
    *,
    name: str,
    run_scripts: Sequence[Path],
    partition: str,
    time_limit: str,
    sbatch_output_dir: Path,
    cpus_per_run: int,
    mem_gb_per_run: int,
) -> str:
    total_runs = max(1, len(run_scripts))
    total_cpus = max(1, total_runs * int(cpus_per_run))
    total_mem = max(1, total_runs * int(mem_gb_per_run))
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={name}",
        f"#SBATCH --output={sbatch_output_dir}/%x-%j.out",
        f"#SBATCH --partition={partition}",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={total_cpus}",
        f"#SBATCH --mem={total_mem}G",
        f"#SBATCH --time={time_limit}",
        "",
        "set -euo pipefail",
    ]
    for path in run_scripts:
        lines.append(f"{shlex.quote(str(path))} &")
    lines.append("wait")
    return "\n".join(lines) + "\n"


def _launcher_text(meta_scripts: Sequence[Path]) -> str:
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
    ]
    dep = ""
    for path in meta_scripts:
        lines.append(f'jid=$(sbatch {dep}{shlex.quote(str(path))} | awk \'{{print $4}}\')')
        dep = '--dependency=afterok:"$jid" '
    return "\n".join(lines) + "\n"


def _collect_script_text(manifest_path: Path, output_path: Path, python_bin: str) -> str:
    return "\n".join(
        [
            "#!/bin/bash",
            "set -euo pipefail",
            f"cd {shlex.quote(str(REPO_ROOT))}",
            (
                f"{shlex.quote(python_bin)} -m exploratory_experiments.tables.collect_results "
                f"--manifest {shlex.quote(str(manifest_path))} "
                f"--output {shlex.quote(str(output_path))}"
            ),
            "",
        ]
    )


def generate_batch(args: argparse.Namespace) -> Dict[str, Any]:
    batch_dir = Path(args.batch_dir).resolve()
    config_dir = batch_dir / "configs"
    script_dir = batch_dir / "scripts"
    sbatch_output_dir = batch_dir / args.sbatch_output_dir
    config_dir.mkdir(parents=True, exist_ok=True)
    script_dir.mkdir(parents=True, exist_ok=True)
    sbatch_output_dir.mkdir(parents=True, exist_ok=True)

    run_specs = _run_specs(args)
    manifest_rows: List[Dict[str, Any]] = []
    run_script_paths: List[Path] = []

    for idx, spec in enumerate(run_specs):
        config_path = (
            config_dir
            / f"family={_slug(spec.family)}"
            / f"condition={_slug(spec.label)}"
            / f"seed={spec.seed:04d}.yml"
        )
        _write_yaml(config_path, spec.config)

        run_script_path = script_dir / f"run_{idx:04d}.sh"
        run_script_path.write_text(
            _run_script_text(
                config_path=config_path,
                relative_data_dir=spec.relative_data_dir,
                summarize=not args.no_summarize,
                python_bin=args.python_bin,
            )
        )
        run_script_path.chmod(0o755)
        run_script_paths.append(run_script_path)

        manifest_rows.append(
            {
                "index": idx,
                "family": spec.family,
                "condition": spec.label,
                "seed": spec.seed,
                "description": spec.description,
                "config_path": str(config_path),
                "run_script": str(run_script_path),
                "data_dir": spec.relative_data_dir,
                "run_dir": str((REPO_ROOT / "data" / spec.relative_data_dir).resolve()),
            }
        )

    manifest_path = batch_dir / "manifest.jsonl"
    with manifest_path.open("w") as stm:
        for row in manifest_rows:
            stm.write(json.dumps(row, sort_keys=True) + "\n")

    meta_scripts: List[Path] = []
    max_per_submit = max(1, int(args.max_per_submit))
    for batch_idx in range(0, len(run_script_paths), max_per_submit):
        group = run_script_paths[batch_idx : batch_idx + max_per_submit]
        meta_idx = batch_idx // max_per_submit
        meta_path = script_dir / f"meta_{meta_idx:03d}.sh"
        meta_path.write_text(
            _meta_script_text(
                name=f"{args.job_name}_{meta_idx:03d}",
                run_scripts=group,
                partition=args.partition,
                time_limit=args.time_limit,
                sbatch_output_dir=sbatch_output_dir,
                cpus_per_run=int(args.cpus_per_run),
                mem_gb_per_run=int(args.mem_gb_per_run),
            )
        )
        meta_path.chmod(0o755)
        meta_scripts.append(meta_path)

    launcher_path = script_dir / "launcher.sh"
    launcher_path.write_text(_launcher_text(meta_scripts))
    launcher_path.chmod(0o755)

    collect_path = script_dir / "collect_results.sh"
    collect_path.write_text(
        _collect_script_text(
            manifest_path=manifest_path,
            output_path=batch_dir / "results.tsv",
            python_bin=args.python_bin,
        )
    )
    collect_path.chmod(0o755)

    summary = {
        "batch_dir": str(batch_dir),
        "num_conditions": len({(row["family"], row["condition"]) for row in manifest_rows}),
        "num_runs": len(manifest_rows),
        "manifest_path": str(manifest_path),
        "launcher_path": str(launcher_path),
        "collect_results_path": str(collect_path),
    }
    summary_path = batch_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate exploratory experiment sweep configs and cluster launchers.")
    parser.add_argument(
        "--batch-dir",
        default="exploratory_experiments/generated/jobs/simulations",
        help="Directory for generated configs, scripts, and manifests.",
    )
    parser.add_argument(
        "--data-dir",
        default="simulations",
        help="Relative output root under data/ for simulation runs.",
    )
    parser.add_argument(
        "--families",
        default=",".join(DEFAULT_FAMILIES),
        help="Comma-separated sweep families to generate.",
    )
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--iterations-per-agent", type=int, default=50)
    parser.add_argument("--base-num-agents", type=int, default=20)
    parser.add_argument("--base-utterance-length", type=int, default=100)
    parser.add_argument("--base-adoption-p", type=float, default=0.05)
    parser.add_argument("--base-compression-thresh", type=float, default=0.6)
    parser.add_argument("--compression-interval", type=int, default=10)
    parser.add_argument("--compression-start", type=int, default=5)
    parser.add_argument("--log-frequency", type=int, default=10)
    parser.add_argument("--target-degree", type=float, default=4.0)
    parser.add_argument("--n-values", default="10,20,40,80")
    parser.add_argument("--utterance-values", default="10,50,100,200")
    parser.add_argument("--split-component-values", default="1,2,3")
    parser.add_argument("--compression-thresh-values", default="0.4,0.5,0.6,0.7")
    parser.add_argument("--bernoulli-p-values", default="0.001,0.01,0.05,0.2,0.5")
    parser.add_argument("--bernoulli-novelty-values", default="0.0,0.25,0.5,0.75")
    parser.add_argument("--birth-death-persistent-generation-values", default="100,25")
    parser.add_argument("--birth-death-nonpersistent-generation-values", default="100")
    parser.add_argument("--cascade-rules", default="VoicingAssimilation,NasalAssimilation")
    parser.add_argument("--cascade-tick", type=int, default=500)
    parser.add_argument("--post-cascade-ticks", type=int, default=1000)
    parser.add_argument("--cascade-fraction", type=float, default=0.25)
    parser.add_argument("--log-normal-mu", type=float, default=1.2)
    parser.add_argument("--log-normal-sigma", type=float, default=0.35)
    parser.add_argument("--stem-count", type=int, default=1000)
    parser.add_argument("--affix-count", type=int, default=10)
    parser.add_argument("--stem-template", default="S_CVCCVCj")
    parser.add_argument("--affix-template", default="S_CVC")
    parser.add_argument("--dialect-different-stems", type=int, default=50)
    parser.add_argument("--dialect-different-stems-values", default="25,10,5")
    parser.add_argument("--dialects", type=int, default=10)
    parser.add_argument("--random-affix-count", type=int, default=6)
    parser.add_argument("--python-bin", default="python3")
    parser.add_argument("--max-per-submit", type=int, default=10)
    parser.add_argument("--job-name", default="lang_behaviour")
    parser.add_argument("--partition", default="cpu")
    parser.add_argument("--time-limit", default="120:00:00")
    parser.add_argument("--cpus-per-run", type=int, default=1)
    parser.add_argument("--mem-gb-per-run", type=int, default=8)
    parser.add_argument("--sbatch-output-dir", default="sbatch_output")
    parser.add_argument(
        "--no-summarize",
        action="store_true",
        help="Skip per-run summary generation after run.py exits.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    summary = generate_batch(args)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
