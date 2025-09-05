import random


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
        "lexicon_update": "lexicon_update_params",
        "contact_policy": "contact_policy_params",
    }
    _apply_aliases(config["population_params"]["agent_params"], agent_aliases)

    sched_params = config.setdefault("scheduler_params", {})
    if "seed" not in sched_params:
        sched_params["seed"] = rng.getrandbits(32)

    net_params = config["population_params"].setdefault("network_params", {})
    if "seed" not in net_params:
        net_params["seed"] = rng.getrandbits(32)

    ag_params = config["population_params"].setdefault("agent_params", {})
    contact = ag_params.setdefault("contact_policy_params", {})
    if "seed" not in contact:
        contact["seed"] = rng.getrandbits(32)

    adoption = ag_params.setdefault("adoption_params", {})
    if "seed" not in adoption:
        adoption["seed"] = rng.getrandbits(32)

    lexupd = ag_params.setdefault("lexicon_update_params", {})
    steps = list(lexupd.get("steps", []) or [])
    for entry in steps:
        if not isinstance(entry, dict):
            continue
        if "induction" in entry and isinstance(entry["induction"], dict):
            spec = entry["induction"]
            params = spec.setdefault("params", {})
            if "seed" not in params:
                params["seed"] = rng.getrandbits(32)
    if steps:
        lexupd["steps"] = steps

    events = config.pop("events", {})
    config["events"] = {}
    for ev in events or []:
        t = int(ev.get("tick"))
        params = dict(ev.get("params", {}) or {})
        etype = str(ev.get("type", "")).lower()
        if etype in {"split", "merge"} and "seed" not in params:
            params["seed"] = rng.getrandbits(32)
        ev["params"] = params
        if t not in config["events"]:
            config["events"][t] = []
        config["events"][t].append(ev)

    ilm_block = cfg.get("ilm")
    if ilm_block is not None:
        config["ilm_params"] = ilm_block

    semantics_block = cfg.get("semantics")
    if semantics_block is not None:
        config["semantics_params"] = semantics_block

    return config
