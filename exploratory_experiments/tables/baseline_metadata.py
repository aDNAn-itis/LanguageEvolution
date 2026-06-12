"""Shared baseline metadata for exploratory experiment sweeps.

Each sweep family varies one simulator setting around a canonical condition.
Most labels mirror the simulator defaults used by exploratory_experiments.jobs.generate_simulations;
event-style families use their family-specific reference condition.
"""

from __future__ import annotations

from typing import Dict


BASELINE_CONDITIONS: Dict[str, str] = {
    "adoption_method": "bernoulli",
    "bernoulli_novelty": "novelty_0",
    "bernoulli_probability": "p_0_05",
    "birth_death": "none",
    "cascade_targeting": "all",
    "compression": "drastic_thresh_0_6",
    "compression_threshold": "drastic_thresh_0_6",
    "dialect_variation": "different_stems_50",
    "affix_inventory": "latin_6",
    "form_targeting": "cell_only",
    "population_size": "n_20",
    "population_split": "components_1",
    "scheduler": "sync",
    "topology": "scale_free_m_2",
    "utterance_length": "u_100",
}

GLOBAL_DEFAULT_BASELINE_CONDITIONS = frozenset(
    {
        ("adoption_method", "bernoulli"),
        ("bernoulli_novelty", "novelty_0"),
        ("bernoulli_probability", "p_0_05"),
        ("birth_death", "none"),
        ("compression", "drastic_thresh_0_6"),
        ("compression_threshold", "drastic_thresh_0_6"),
        ("form_targeting", "cell_only"),
        ("population_size", "n_20"),
        ("population_split", "components_1"),
        ("scheduler", "sync"),
        ("topology", "scale_free_m_2"),
        ("utterance_length", "u_100"),
    }
)


def baseline_condition(family: str) -> str:
    return BASELINE_CONDITIONS.get(family, "")


def is_baseline_condition(family: str, condition: str) -> bool:
    baseline = baseline_condition(family)
    return bool(baseline) and condition == baseline


def is_global_default_baseline_condition(family: str, condition: str) -> bool:
    return (family, condition) in GLOBAL_DEFAULT_BASELINE_CONDITIONS
