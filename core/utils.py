import importlib
import random
import warnings
from pathlib import Path
from typing import Optional, Union
import yaml


def _apply_aliases(d: dict, mapping: dict) -> None:
    """In-place map of human-friendly keys to internal canonical keys.

    If the destination key already exists, the source is left untouched
    (so explicit canonical config wins over alias).
    """
    if not isinstance(d, dict):
        return
    for src, dst in mapping.items():
        if src in d and dst not in d:
            d[dst] = d.pop(src)


def normalise_yaml(cfg):
    cfg = dict(cfg)

    seed = cfg.get("seed")
    if seed is None:
        raise ValueError(
            "Top-level 'seed' must be specified in the configuration for reproducibility."
        )

    rng = random.Random(seed)

    lang_params = cfg.get("language")
    agent_params = cfg.get("agent")
    pop_params = cfg.get("population")
    sim_params = cfg.get("simulation")
    out_params = cfg.get("output")

    config = sim_params
    config["seed"] = seed
    config["collector_params"] = out_params
    config["population_params"] = pop_params
    config["population_params"]["agent_params"] = agent_params
    config["population_params"]["language_params"] = lang_params

    _apply_aliases(
        config,
        {
            "scheduler": "scheduler_params",
        },
    )

    _apply_aliases(
        config["population_params"],
        {
            "network": "network_params",
        },
    )

    agent_aliases = {
        "adoption_policy": "adoption_params",
        "compression_policy": "compression_params",
        "contact_policy": "contact_policy_params",
    }
    _apply_aliases(config["population_params"]["agent_params"], agent_aliases)

    # Derive all module seeds unconditionally from the top-level seed.
    # Sub-module seed overrides in YAML are silently replaced.
    sched_params = config.setdefault("scheduler_params", {})
    sched_params["seed"] = rng.getrandbits(32)

    net_params = config["population_params"].setdefault("network_params", {})
    net_params["seed"] = rng.getrandbits(32)

    ag_params = config["population_params"].setdefault("agent_params", {})
    contact = ag_params.setdefault("contact_policy_params", {})
    contact["seed"] = rng.getrandbits(32)

    adoption = ag_params.setdefault("adoption_params", {})
    adoption["seed"] = rng.getrandbits(32)

    compression = ag_params.setdefault("compression_params", {})
    compression["seed"] = rng.getrandbits(32)

    ag_params.setdefault("compression_interval", 1)
    ag_params.setdefault("compression_start", 0)

    # ILM and semantics seeds are derived from the main rng *before* events,
    # so that adding/removing events does not shift ILM/semantics seeds.
    ilm_block = cfg.get("ilm")
    if ilm_block is not None:
        ilm_cfg = dict(ilm_block) if isinstance(ilm_block, dict) else ilm_block
        if isinstance(ilm_cfg, dict) and "enabled" in ilm_cfg:
            warnings.warn(
                "The 'ilm.enabled' flag is ignored. ILM is enabled whenever "
                "the 'ilm' block is present; remove the 'ilm' block to disable ILM.",
                UserWarning,
                stacklevel=2,
            )
            ilm_cfg.pop("enabled", None)
        if isinstance(ilm_cfg, dict):
            mentorship = ilm_cfg.setdefault("mentorship", {})
            mentorship["seed"] = rng.getrandbits(32)
            network = ilm_cfg.setdefault("network", {})
            if isinstance(network, dict):
                network["seed"] = rng.getrandbits(32)
        config["ilm_params"] = ilm_cfg

    semantics_block = cfg.get("semantics")
    if semantics_block is not None:
        if isinstance(semantics_block, dict):
            semantics_block["seed"] = rng.getrandbits(32)
        config["semantics_params"] = semantics_block

    # Events use a separate RNG so their count doesn't shift any other seeds.
    event_rng = random.Random(f"{seed}:events")
    events = config.pop("events", {})
    config["events"] = {}
    for ev in events or []:
        t = int(ev.get("tick"))
        params = dict(ev.get("params", {}) or {})
        etype = str(ev.get("type", "")).lower()
        if etype in {
            "split",
            "merge",
            "cascade",
            "compression_policy",
            "set_compression_policy",
            "adoption_policy",
            "set_adoption_policy",
        }:
            params["seed"] = event_rng.getrandbits(32)
        ev["params"] = params
        if t not in config["events"]:
            config["events"][t] = []
        config["events"][t].append(ev)

    return config


def _deep_merge_dicts(base: dict, override: dict) -> dict:
    """Recursively merge two dicts, with override taking precedence.

    - Only dicts are merged recursively; lists/scalars are replaced entirely.
    - None in override does not delete base; base value is kept in that case.
    """
    if not isinstance(base, dict) or not isinstance(override, dict):
        return override if override is not None else base
    merged = dict(base)
    for key, override_value in (override or {}).items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            merged[key] = _deep_merge_dicts(base_value, override_value)
        else:
            if override_value is not None:
                merged[key] = override_value
    return merged


def _load_yaml(path: Union[str, Path]) -> dict:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data or {}


def build_merged_config(override_cfg_path: Optional[Union[str, Path]] = None) -> dict:
    """Load default experiment YAML and optional override, deep-merge, and normalise.

    Returns a dict suitable to construct Simulation(**cfg_dict).
    """
    project_root = Path(__file__).resolve().parents[1]
    default_cfg_path = project_root / "experiments" / "default.yml"

    default_cfg = _load_yaml(default_cfg_path)
    if override_cfg_path:
        override_cfg = _load_yaml(override_cfg_path)
        merged = _deep_merge_dicts(default_cfg, override_cfg)
    else:
        merged = default_cfg
    return normalise_yaml(merged)


def load_component(module):
    parts = module.split(".")
    try:
        module, component = ".".join(parts[:-1]), parts[-1]
        module = importlib.import_module(module)
        return getattr(module, component)
    # Try to see if it is an attribute of a component of the module.
    except ModuleNotFoundError:
        module, component, attr = (
            ".".join(parts[:-2]), parts[-2], parts[-1]
        )
        module = importlib.import_module(module)
        component = getattr(module, component)
        return getattr(component, attr)
    # This will fail before it gets here:
    return None
