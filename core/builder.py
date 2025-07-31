from __future__ import annotations

import logging
import os
from typing import Any, Dict, Tuple, Sequence

import core.utils as utils
from core.lexicon.lexicon import Lexicon, gen_relative_frequencies
from core.morphology.morphology import Morphology
from core.phonology.phonrules import Cascade
from core.population import Population
from core.scheduler import StepScheduler

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _generate_dummy_strings(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


# ---------------------------------------------------------------------------
# Public facing builder
# ---------------------------------------------------------------------------

def build(cfg: Dict[str, Any]) -> Tuple[Population, StepScheduler, list, str]:
    """Build all runtime objects from a loaded YAML config dict.

    Returns
    -------
    (population, scheduler, metrics_list, output_dir)
    """

    # 1. I/O
    output_dir = cfg.get("output_dir", "data/run")
    os.makedirs(output_dir, exist_ok=True)

    # 2. Lexicon ----------------------------------------------------------------
    from core.lexicon import templates as tpl

    lex_cfg = cfg.get("lexicon", {})
    stem_cfg = lex_cfg.get("stems", {})
    affix_cfg = lex_cfg.get("affixes", {})

    num_stems = stem_cfg.get("count", 1000)
    num_affixes = affix_cfg.get("count", 10)

    # Build stem and affix inventories using templates when possible.
    stem_template_name = stem_cfg.get("template", "S_CVCCVCj")
    stem_other_tmpl_names: Sequence[str] = stem_cfg.get("other_templates", [])

    if stem_template_name in tpl.TEMPLATES:
        stem_template = tpl.TEMPLATES[stem_template_name]
        other_templates = [tpl.TEMPLATES[t] for t in stem_other_tmpl_names if t in tpl.TEMPLATES]
        stem_lex = Lexicon(stem_template, other_templates)
        stems = stem_lex.random(num_stems)
    else:
        stems = _generate_dummy_strings("s", num_stems)

    affix_template_name = affix_cfg.get("template", "S_CVC")
    if affix_template_name in tpl.TEMPLATES:
        affix_template = tpl.TEMPLATES[affix_template_name]
        affixes_lex = Lexicon(affix_template, length_balance=True)
        affixes = affixes_lex.random(num_affixes)
    else:
        affixes = _generate_dummy_strings("+a", num_affixes)

    slot_freqs = gen_relative_frequencies(affixes)

    # 3. Phonology --------------------------------------------------------------
    import core.phonology.rule_library as rl

    phon_cfg = cfg.get("phonology", {})
    dialects = phon_cfg.get("dialects", 1)
    rule_bundle_names = phon_cfg.get("rule_bundles", [])

    # If the config passes a single string (e.g. "conservative"), wrap it.
    if isinstance(rule_bundle_names, str):
        rule_bundle_names = [rule_bundle_names]

    def _resolve_bundle(name: str):
        key = name.upper()
        if hasattr(rl, key):
            return getattr(rl, key)
        # Allow shorthand like "conservative" → CONSERVATIVE_1
        if key == "CONSERVATIVE":
            return rl.CONSERVATIVE_1
        if key == "RADICAL":
            return rl.RADICAL_1
        raise ValueError(f"Unknown rule bundle: {name}")

    if rule_bundle_names:
        bundles = [_resolve_bundle(n) for n in rule_bundle_names]
    else:
        # Default set copied from preliminary/simulation_main.py
        bundles = [
            rl.CONSERVATIVE_1,
            rl.CONSERVATIVE_2,
            rl.RADICAL_1,
            rl.RADICAL_2,
            rl.FRONTING_APOCOPE_FORTITION,
        ]

    # Ensure we have enough bundles for the requested dialects
    if dialects > len(bundles):
        bundles.extend([bundles[-1]] * (dialects - len(bundles)))

    cascades = [Cascade(*rules) for rules in bundles[:dialects]]

    # 4. Morphology -------------------------------------------------------------
    # Use the first cascade as prototype; others will be assigned per agent later.
    morphology = Morphology(
        stem_list=stems,
        affix_list=affixes,
        slot_frequencies=slot_freqs,
        cascade=cascades[0],
    )

    # 5. Population -------------------------------------------------------------
    pop_cfg = cfg.get("population", {})
    num_agents = pop_cfg.get("num_agents", 4)
    p_accept = pop_cfg.get("probability_of_acceptance", 0.01)
    network_kind = pop_cfg.get("network", {}).get("type", "scale_free")

    population = Population(
        base_morphology=morphology,
        num_agents=num_agents,
        probability_of_acceptance=p_accept,
        network_kind=network_kind,
        cascades=cascades,
    )

    # 6. Scheduler --------------------------------------------------------------
    iterations = cfg.get("iterations", 1)
    scheduler = StepScheduler(iterations)

    # 7. Metrics list -----------------------------------------------------------
    from core.metrics import (
        LexiconDumpMetric,
        SystemRewardMetric,
        SynonymStatsMetric,
        ImageDumpMetric,
        ExtensionMetric,
    )

    metrics_list = [
        LexiconDumpMetric(every=1),
        SystemRewardMetric(every=1),
        SynonymStatsMetric(every=1),
        ImageDumpMetric(every=10),
    ]

    # Optional: extension / update strategy
    ext_cfg = cfg.get("extension", {})
    if ext_cfg:
        method = ext_cfg.get("method", "drastic")
        every = ext_cfg.get("every", 1)
        params = {k: v for k, v in ext_cfg.items() if k not in {"method", "every"}}
        metrics_list.append(ExtensionMetric(method=method, every=every, **params))

    return population, scheduler, metrics_list, output_dir

