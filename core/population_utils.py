import hashlib
import importlib
import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

import core.phonology.rule_library as rl
import core.phonology.phonrules as phonrules
from core.phonology.phonemes import MORPH_BOUNDARY
from core.phonology.phonrules import RULES
from core.lexicon.lexicon import Lexicon, gen_relative_frequencies
from core.lexicon.templates import TEMPLATES
from core.forms.morphology import Morphology
from core.forms.utils import make_form
from core.cache import (
    morph_cache_key,
    morph_cache_path,
    load_json_gz,
    save_json_gz,
)

from absl import logging


def make_lexicon_params(num_agents: int, language_params: dict):
    stems = Lexicon(
        template=TEMPLATES[language_params["stems"]["template"]],
        other_templates=[
            TEMPLATES[t] for t in language_params["stems"].get("other_templates", [])
        ],
        forms=language_params["stems"].get("forms_path", None),
    )
    affixes = Lexicon(
        template=TEMPLATES[language_params["affixes"]["template"]],
        length_balance=True,
    )

    stem_list = language_params["stems"].get("explicit_list", None)

    base_alist = language_params["affixes"].get("explicit_list", None)
    affix_list = base_alist * num_agents if base_alist else None

    additional_rules = language_params["phonology"].get(
        "additional_rules",
        None,
    )
    if additional_rules:
        importlib.import_module(additional_rules)
   # Honor explicit empty list [] in YAML: build an empty cascade, do not fallback
    # to preset bundles. Only when the key is missing or None do we use presets.
    rules_cfg = language_params["phonology"].get("rules", None)
    if rules_cfg is None:
        # No explicit rule config provided: use preset bundles for diversity
        rule_bundles = [
            rl.CONSERVATIVE_1,
            rl.CONSERVATIVE_2,
            rl.RADICAL_1,
            rl.RADICAL_2,
            rl.FRONTING_APOCOPE_FORTITION,
        ]
    else:
        # Explicit list provided (possibly empty). Build a single bundle from it.
        rule_list = [RULES[name] for name in rules_cfg]
        rule_bundles = [rule_list]

    boundary = language_params.get("boundary", MORPH_BOUNDARY)
    return stems, affixes, rule_bundles, stem_list, affix_list, boundary


def maybe_split_affixes(
    base_affixes: List[str], num_agents: int, language_params: dict
) -> Optional[List[List[str]]]:
    split_affix_list_among_agents = language_params["affixes"].get(
        "split_among_agents", None
    )
    if not split_affix_list_among_agents:
        return None
    if len(base_affixes) % num_agents != 0:
        raise ValueError("Affix list must divide evenly among agents.")
    chunk = len(base_affixes) // num_agents
    return [base_affixes[i * chunk : (i + 1) * chunk] for i in range(num_agents)]


def make_cascades(
    bundles: Sequence[Sequence[phonrules.Rule]], num_dialects: int
) -> List[phonrules.Cascade]:
    """Construct per-dialect cascades.

    - If bundles is empty, construct `num_dialects` empty cascades (no rules).
    - If bundles has k bundles, repeat the last to cover all dialects.
    - Each bundle may itself be empty to represent no initial rules.
    """
    if not bundles:
        return [phonrules.Cascade(*[]) for _ in range(max(1, num_dialects))]
    # Ensure enough bundles for all dialects
    while len(bundles) < num_dialects:
        bundles = list(bundles) + [bundles[-1]]
    return [phonrules.Cascade(*b) for b in bundles[:num_dialects]]


def make_dialects(
    stems_lex: Lexicon,
    affixes_lex: Lexicon,
    base_stems: List[str],
    base_affixes: List[str],
    num_dialects: int,
    diff_stems: int,
    diff_affixes: int,
    rng,
) -> Tuple[List[List[str]], List[List[str]]]:
    dial_stems: List[List[str]] = []
    dial_affixes: List[List[str]] = []

    # Build stems per dialect: draw replacements from the broader lexicon and enforce uniqueness.
    for _ in range(num_dialects):
        if diff_stems <= 0:
            dial_stems.append(list(base_stems))
        else:
            new_stems = list(base_stems)
            stem_indices = list(range(len(base_stems)))
            updated_stems = stems_lex.random(diff_stems)
            for stem in updated_stems:
                if stem in new_stems:
                    continue
                idx = rng.choice(stem_indices)
                new_stems[idx] = stem
            dial_stems.append(new_stems)

    # Build affixes per dialect: draw replacements from the broader lexicon. Do not enforce uniqueness.
    for _ in range(num_dialects):
        if diff_affixes <= 0:
            dial_affixes.append(list(base_affixes))
        else:
            new_affixes = list(base_affixes)
            affix_indices = list(range(len(base_affixes)))
            updated_affixes = affixes_lex.random(diff_affixes)
            for affix in updated_affixes:
                idx = rng.choice(affix_indices)
                new_affixes[idx] = affix
            dial_affixes.append(new_affixes)

    return dial_stems, dial_affixes


def make_blank_morphology_like(src: Morphology) -> Morphology:
    m = Morphology(
        stem_list=list(src.stem_list),
        affix_list=list(src.affix_list),
        cascade=src.cascade,
        slot_frequencies=list(src.slot_probabilities),
        origin_dialect_idx=src.origin_dialect_idx,
        seed=getattr(src, "seed", 0),
        boundary=src.boundary,
    )
    # Set all forms to empty variants preserving structure
    for stem in m.stem_list:
        wf = m.word_forms[stem]
        new_forms = [make_form("", "") for _ in range(len(wf.forms))]
        wf.set_forms(new_forms, reset_signature=True)
    m._compute_signatures_and_paradigms()
    m.transfers = [0] * len(m.stem_list)
    m.stem_changes = [False] * len(m.stem_list)
    return m


def build_morphologies_with_cache(
    num_agents: int,
    language_params: dict,
    rng,
    cache_params: Optional[dict] = None,
    seed: Optional[int] = None,
) -> List[Morphology]:
    """Build initial morphologies for all agents with transparent caching.

    Attempts to load from cache; on miss, constructs morphologies and saves.
    """
    cache_cfg = cache_params or {}
    cache_enabled = bool(cache_cfg.get("enabled", True))
    if cache_enabled:
        include_seed = bool(cache_cfg.get("include_seed", True))
        cache_root = Path(cache_cfg.get("dir", "data/_cache_populations"))
        # Use the explicit seed when provided; otherwise, omit from the key.
        key = morph_cache_key(
            num_agents=num_agents,
            language_params=language_params,
            include_seed=include_seed,
            seed=seed,
        )
        cache_file = morph_cache_path(key, base=cache_root)
        snapshot = load_json_gz(cache_file)
        if snapshot and isinstance(snapshot, dict):
            payloads = snapshot.get("morphologies")
            if payloads:
                if not include_seed:
                    logger.warning(
                        "Loading cached morphologies with include_seed=False. "
                        "Initial agent configurations are fixed regardless of "
                        "the top-level seed. Set include_seed=True (default) "
                        "if this is not intended."
                    )
                else:
                    logger.info("Loaded initial morphologies from cache.")
                return [Morphology.from_serializable(p) for p in payloads]

    (
        stems,
        affixes,
        rule_bundles,
        stem_list,
        affix_list,
        boundary,
    ) = make_lexicon_params(num_agents, language_params)

    if stem_list and language_params["stems"]["count"] != len(stem_list):
        raise ValueError("Stem list must be the same length as the stem count.")

    # global pools
    base_stems = (
        list(stem_list)
        if stem_list is not None
        else stems.random(language_params["stems"]["count"], reshuffle=False)
    )
    base_affixes = (
        list(affix_list)
        if affix_list is not None
        else affixes.random(language_params["affixes"]["count"])
    )

    per_agent_affixes = maybe_split_affixes(base_affixes, num_agents, language_params)
    cascades = make_cascades(rule_bundles, language_params["dialects"])
    dial_stems, dial_affixes = make_dialects(
        stems,
        affixes,
        base_stems,
        base_affixes,
        language_params.get("dialects", 1),
        language_params.get("dialect_different_stems", 0),
        language_params.get("dialect_different_affixes", 0),
        rng,
    )

    shared_slot_freqs = language_params.get("shared_slot_frequencies", False)
    # Pre-compute a single frequency vector when agents share slot probabilities.
    if shared_slot_freqs:
        ref_affs = per_agent_affixes[0] if per_agent_affixes else (
            dial_affixes[0]
        )
        _shared_freqs = gen_relative_frequencies(ref_affs)

    morphs: List[Morphology] = []
    for idx in range(num_agents):
        d_idx = (
            idx
            if language_params.get("agent_is_dialect", False)
            else rng.randrange(language_params.get("dialects", 1))
        )
        affs = per_agent_affixes[idx] if per_agent_affixes else dial_affixes[d_idx]
        slot_freqs = _shared_freqs if shared_slot_freqs else gen_relative_frequencies(affs)
        morph = Morphology(
            stem_list=dial_stems[d_idx],
            affix_list=affs,
            cascade=cascades[d_idx],
            slot_frequencies=slot_freqs,
            origin_dialect_idx=int(d_idx),
            seed=seed,
            boundary=boundary,
        )
        morphs.append(morph)

    if cache_enabled:
        payloads = [m.to_serializable() for m in morphs]
        snapshot = {
            "num_agents": num_agents,
            "morphologies": payloads,
        }
        save_json_gz(cache_file, snapshot)
    return morphs
