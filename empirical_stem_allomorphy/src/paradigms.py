"""Shared paradigm profiles and feature-bundle configuration."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

@dataclass(frozen=True)
class ParadigmProfile:
    """Declares the scope and ordered feature bundles for a paradigm setup."""

    profile_id: str
    language: str
    part_of_speech: str
    description: str
    supported_cells: Tuple[str, ...]
    default_cells: Tuple[str, ...]


ITALIAN_VERB_PRESENT_INDICATIVE_SUBJUNCTIVE_CELLS: Tuple[str, ...] = (
    "prs.ind.1.sg",
    "prs.ind.2.sg",
    "prs.ind.3.sg",
    "prs.ind.1.pl",
    "prs.ind.2.pl",
    "prs.ind.3.pl",
    "prs.sbjv.1.sg",
    "prs.sbjv.2.sg",
    "prs.sbjv.3.sg",
    "prs.sbjv.1.pl",
    "prs.sbjv.2.pl",
    "prs.sbjv.3.pl",
)

ESTONIAN_NOUN_CASE12_CELLS: Tuple[str, ...] = (
    "nom.sg",
    "gen.sg",
    "part.sg",
    "ill.sg",
    "iness.sg",
    "elat.sg",
    "nom.pl",
    "gen.pl",
    "part.pl",
    "ill.pl",
    "iness.pl",
    "elat.pl",
)

FINNISH_NOUN_CASE12_CELLS: Tuple[str, ...] = (
    "nom.sg",
    "gen.sg",
    "part.sg",
    "ill.sg",
    "iness.sg",
    "elat.sg",
    "nom.pl",
    "gen.pl",
    "part.pl",
    "ill.pl",
    "iness.pl",
    "elat.pl",
)

FRENCH_VERB_PRESENT_INDICATIVE_SUBJUNCTIVE_CELLS: Tuple[str, ...] = (
    "ind.prs.1.sg",
    "ind.prs.2.sg",
    "ind.prs.3.sg",
    "ind.prs.1.pl",
    "ind.prs.2.pl",
    "ind.prs.3.pl",
    "sbjv.prs.1.sg",
    "sbjv.prs.2.sg",
    "sbjv.prs.3.sg",
    "sbjv.prs.1.pl",
    "sbjv.prs.2.pl",
    "sbjv.prs.3.pl",
)

HUNGARIAN_NOUN_CASE12_CELLS: Tuple[str, ...] = (
    "nom.sg",
    "acc.sg",
    "dat.sg",
    "inst.sg",
    "trans.sg",
    "in_ess.sg",
    "nom.pl",
    "acc.pl",
    "dat.pl",
    "inst.pl",
    "trans.pl",
    "in_ess.pl",
)

LATIN_VERB_PRESENT_ACTIVE_INDICATIVE_SUBJUNCTIVE_CELLS: Tuple[str, ...] = (
    "prs.act.ind.1.sg",
    "prs.act.ind.2.sg",
    "prs.act.ind.3.sg",
    "prs.act.ind.1.pl",
    "prs.act.ind.2.pl",
    "prs.act.ind.3.pl",
    "prs.act.sbjv.1.sg",
    "prs.act.sbjv.2.sg",
    "prs.act.sbjv.3.sg",
    "prs.act.sbjv.1.pl",
    "prs.act.sbjv.2.pl",
    "prs.act.sbjv.3.pl",
)


DEFAULT_PROFILE_ID = "italian_verbs_present_indicative_subjunctive"


PARADIGM_PROFILES: Dict[str, ParadigmProfile] = {
    DEFAULT_PROFILE_ID: ParadigmProfile(
        profile_id=DEFAULT_PROFILE_ID,
        language="italian",
        part_of_speech="verb",
        description=(
            "Italian verbs, present indicative + present subjunctive, "
            "all persons singular/plural"
        ),
        supported_cells=ITALIAN_VERB_PRESENT_INDICATIVE_SUBJUNCTIVE_CELLS,
        default_cells=ITALIAN_VERB_PRESENT_INDICATIVE_SUBJUNCTIVE_CELLS,
    ),
    "estonian_nouns_case12": ParadigmProfile(
        profile_id="estonian_nouns_case12",
        language="estonian",
        part_of_speech="noun",
        description=(
            "Estonian nouns, 12-cell case profile: nominative/genitive/partitive/"
            "illative/inessive/elative across singular and plural"
        ),
        supported_cells=ESTONIAN_NOUN_CASE12_CELLS,
        default_cells=ESTONIAN_NOUN_CASE12_CELLS,
    ),
    "finnish_nouns_case12": ParadigmProfile(
        profile_id="finnish_nouns_case12",
        language="finnish",
        part_of_speech="noun",
        description=(
            "Finnish nouns, 12-cell case profile: nominative/genitive/partitive/"
            "illative/inessive/elative across singular and plural"
        ),
        supported_cells=FINNISH_NOUN_CASE12_CELLS,
        default_cells=FINNISH_NOUN_CASE12_CELLS,
    ),
    "french_verbs_present_indicative_subjunctive": ParadigmProfile(
        profile_id="french_verbs_present_indicative_subjunctive",
        language="french",
        part_of_speech="verb",
        description=(
            "French verbs, present indicative + present subjunctive, "
            "all persons singular/plural"
        ),
        supported_cells=FRENCH_VERB_PRESENT_INDICATIVE_SUBJUNCTIVE_CELLS,
        default_cells=FRENCH_VERB_PRESENT_INDICATIVE_SUBJUNCTIVE_CELLS,
    ),
    "hungarian_nouns_case12": ParadigmProfile(
        profile_id="hungarian_nouns_case12",
        language="hungarian",
        part_of_speech="noun",
        description=(
            "Hungarian nouns, 12-cell case profile: nominative/accusative/"
            "dative/instrumental/translative/inessive across singular and plural"
        ),
        supported_cells=HUNGARIAN_NOUN_CASE12_CELLS,
        default_cells=HUNGARIAN_NOUN_CASE12_CELLS,
    ),
    "latin_verbs_present_active_indicative_subjunctive": ParadigmProfile(
        profile_id="latin_verbs_present_active_indicative_subjunctive",
        language="latin",
        part_of_speech="verb",
        description=(
            "Latin verbs, present active indicative + present active subjunctive, "
            "all persons singular/plural"
        ),
        supported_cells=LATIN_VERB_PRESENT_ACTIVE_INDICATIVE_SUBJUNCTIVE_CELLS,
        default_cells=LATIN_VERB_PRESENT_ACTIVE_INDICATIVE_SUBJUNCTIVE_CELLS,
    ),
}


def get_profile(profile_id: str = DEFAULT_PROFILE_ID) -> ParadigmProfile:
    """Resolve a paradigm profile by ID."""
    if profile_id not in PARADIGM_PROFILES:
        known = ", ".join(sorted(PARADIGM_PROFILES))
        raise KeyError(f"Unknown paradigm profile '{profile_id}'. Known: {known}")
    return PARADIGM_PROFILES[profile_id]


def resolve_cells(
    profile_id: str = DEFAULT_PROFILE_ID,
    cells: Sequence[str] | None = None,
) -> Tuple[str, ...]:
    """Return an ordered and validated cell tuple for a profile."""
    profile = get_profile(profile_id)
    if not cells:
        return profile.default_cells

    wanted = [cell.strip() for cell in cells if cell and cell.strip()]
    wanted_set = set(wanted)
    unsupported = [cell for cell in wanted if cell not in profile.supported_cells]
    if unsupported:
        bad = ", ".join(sorted(set(unsupported)))
        raise ValueError(
            f"Unsupported cells for profile '{profile_id}': {bad}"
        )

    ordered = tuple(cell for cell in profile.supported_cells if cell in wanted_set)
    if not ordered:
        raise ValueError(f"No valid cells selected for profile '{profile_id}'")
    return ordered


def resolve_profile_cells(
    profile_id: Optional[str],
    cells: Optional[Sequence[str]],
) -> Tuple[Optional[ParadigmProfile], Optional[Tuple[str, ...]]]:
    """Resolve an optional profile and cell tuple from CLI-style arguments.

    Returns ``(profile, ordered_cells)`` where either or both may be ``None``
    when no profile was requested and no cells were provided.
    """
    if not profile_id:
        if cells:
            tokens = (str(cell).strip() for cell in cells)
            ordered = tuple(dict.fromkeys(token for token in tokens if token))
            return None, ordered or None
        return None, None
    profile = get_profile(profile_id)
    return profile, resolve_cells(profile_id, cells)


def add_profile_cell_arguments(
    parser: argparse.ArgumentParser,
    *,
    profile_default: Optional[str] = DEFAULT_PROFILE_ID,
    profile_help: str = "Paradigm profile ID (controls language/POS/default cell bundle order).",
    cells_help: str = "Optional subset of profile cells to process (kept in profile order).",
) -> None:
    """Add shared ``--profile`` and ``--cells`` arguments."""
    parser.add_argument(
        "--profile",
        type=str,
        default=profile_default,
        help=profile_help,
    )
    parser.add_argument(
        "--cells",
        nargs="+",
        default=None,
        help=cells_help,
    )


def default_profile_for_language(language: str) -> str:
    """Return the default profile ID for a language token."""
    token = str(language or "").strip().lower()
    if not token:
        raise KeyError("Language token is required")

    matches = sorted(
        profile.profile_id
        for profile in PARADIGM_PROFILES.values()
        if profile.language == token
    )
    if not matches:
        supported = ", ".join(sorted({profile.language for profile in PARADIGM_PROFILES.values()}))
        raise KeyError(
            f"No paradigm profile registered for language '{token}'. Supported: {supported}"
        )
    if len(matches) > 1:
        listed = ", ".join(matches)
        raise ValueError(
            f"Multiple profiles found for language '{token}': {listed}. "
            "Pass --profile explicitly."
        )
    return matches[0]
