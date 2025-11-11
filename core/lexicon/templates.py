import pynini as py

from typing import Dict, Sequence

from core.phonology import phonemes as ph

TEMPLATES = {}


def _template(spec: py.FstLike, name: str):
    """Create a named template and store in TEMPLATES."""
    TEMPLATES[name] = spec
    return spec


# Some template definitions

VC = _template(
    ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "VC",
)

CVC = _template(
    ph.CONSONANTS.ques + ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "CVC",
)

CVCCVC = _template(
    (
        ph.CONSONANTS
        + ph.FULL_VOWELS
        + ph.CONSONANTS
        + ph.CONSONANTS.ques
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
    )
    | CVC,
    "CVCCVC",
)

CVCVC = _template(
    (
        ph.CONSONANTS
        + ph.FULL_VOWELS
        + ph.CONSONANTS
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
    )
    | CVC,
    "CVCVC",
)


# Some stressed template definitions

S_V = _template(
    py.accep("'").ques + ph.FULL_VOWELS,
    "S_V",
)

S_VC = _template(
    py.accep("'").ques + ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "S_VC",
)

S_CVC = _template(
    ph.CONSONANTS.ques + py.accep("'").ques + ph.FULL_VOWELS + ph.CONSONANTS.ques,
    "S_CVC",
)

S_CVCCVC = _template(
    (
        ph.CONSONANTS
        + "'"
        + ph.FULL_VOWELS
        + ph.CONSONANTS
        + ph.CONSONANTS.ques
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
    )
    | (ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS + ph.CONSONANTS.ques),
    "S_CVCCVC",
)

S_CVCVC = _template(
    (
        ph.CONSONANTS
        + ph.FULL_VOWELS
        + ph.CONSONANTS
        + "'"
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
    )
    | (ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS + ph.CONSONANTS.ques),
    "S_CVCVC",
)

S_CVCVCj = _template(
    (
        ph.CONSONANTS
        + ph.FULL_VOWELS
        + ph.CONSONANTS
        + "'"
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
        + py.accep("j").ques
    )
    | (
        ph.CONSONANTS.ques
        + py.accep("'")
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
        + py.accep("j").ques
    ),
    "S_CVCVCj",
)

S_CVCCVCj = _template(
    (
        ph.CONSONANTS
        + "'"
        + ph.FULL_VOWELS
        + ph.CONSONANTS
        + ph.CONSONANTS.ques
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
        + py.accep("j").ques
    )
    | (
        ph.CONSONANTS.ques
        + py.accep("'")
        + ph.FULL_VOWELS
        + ph.CONSONANTS.ques
        + py.accep("j").ques
    ),
    "S_CVCCVCj",
)

S_CVCCV = _template(
    (
        ph.CONSONANTS
        + "'"
        + ph.FULL_VOWELS
        + ph.CONSONANTS
        + ph.CONSONANTS.ques
        + ph.FULL_VOWELS
    )
    | (ph.CONSONANTS.ques + py.accep("'") + ph.FULL_VOWELS),
    "S_CVCCV",
)

_gap = ph.GAP_MARKER
keys = list(TEMPLATES.keys())

for n1 in keys:
    # Prefix version
    TEMPLATES[f"{n1}_"] = TEMPLATES[n1] + _gap
    for n2 in keys:
        # Circumfix version
        TEMPLATES[f"{n1}_{n2}"] = TEMPLATES[n1] + _gap + TEMPLATES[n2]


# Template -> List
def template_to_list(template: str) -> Sequence[str]:
    return list(TEMPLATES[template].paths().ostrings())
