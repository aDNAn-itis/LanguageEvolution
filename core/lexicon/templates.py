from __future__ import annotations

import pynini as py

from typing import Dict, Sequence

from core.phonology import phonemes as ph

TEMPLATES: Dict[str, py.FstLike] = {}


def template(spec: py.FstLike, name: str):
    """Register *spec* under *name* and return it."""
    TEMPLATES[name] = spec
    return spec

# ---------------------------------------------------------------------------
# Non-accented templates
# ---------------------------------------------------------------------------

VC = template(
    ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "VC",
)

CVC = template(
    ph.CONSONANTS.ques + ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "CVC",
)

CVCCVC = template(
    (
        ph.CONSONANTS + ph.FULL_VOWELS + ph.CONSONANTS + ph.CONSONANTS.ques + ph.FULL_VOWELS + ph.CONSONANTS.ques
    ) | CVC,
    "CVCCVC",
)

CVCVC = template(
    (
        ph.CONSONANTS + ph.FULL_VOWELS + ph.CONSONANTS + ph.FULL_VOWELS + ph.CONSONANTS.ques
    ) | CVC,
    "CVCVC",
)

# ---------------------------------------------------------------------------
# Accent-bearing templates
# ---------------------------------------------------------------------------

S_V = template(
    py.accep("'").ques + ph.FULL_VOWELS,
    "S_V",
)

S_VC = template(
    py.accep("'").ques + ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "S_VC",
)

S_CVC = template(
    ph.CONSONANTS.ques + py.accep("'").ques + ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "S_CVC",
)

S_CVCCVC = template(
    (
        ph.CONSONANTS + "'" + ph.FULL_VOWELS + ph.CONSONANTS + ph.CONSONANTS.ques + ph.FULL_VOWELS + ph.CONSONANTS.ques
    )
    | (
        ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS + ph.CONSONANTS.ques
    ),
    "S_CVCCVC",
)

S_CVCVC = template(
    (
        ph.CONSONANTS + ph.FULL_VOWELS + ph.CONSONANTS + "'" + ph.FULL_VOWELS + ph.CONSONANTS.ques
    )
    | (
        ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS + ph.CONSONANTS.ques
    ),
    "S_CVCVC",
)

S_CVCVCj = template(
    (
        ph.CONSONANTS + ph.FULL_VOWELS + ph.CONSONANTS + "'" + ph.FULL_VOWELS + ph.CONSONANTS.ques + py.accep("j").ques
    )
    | (
        ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS + ph.CONSONANTS.ques + py.accep("j").ques
    ),
    "S_CVCVCj",
)

S_CVCCVCj = template(
    (
        ph.CONSONANTS + "'" + ph.FULL_VOWELS + ph.CONSONANTS + ph.CONSONANTS.ques + ph.FULL_VOWELS + ph.CONSONANTS.ques + py.accep("j").ques
    )
    | (
        ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS + ph.CONSONANTS.ques + py.accep("j").ques
    ),
    "S_CVCCVCj",
)

S_CVCCV = template(
    (
        ph.CONSONANTS + "'" + ph.FULL_VOWELS + ph.CONSONANTS + ph.CONSONANTS.ques + ph.FULL_VOWELS
    )
    | (
        ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS
    ),
    "S_CVCCV",
)
