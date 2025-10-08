from core.lexicon import templates as t
from core.phonology import phonemes as ph

import pynini as py
from pynini.lib.byte import BYTE

from typing import Dict

SIGSTAR = py.closure(BYTE).optimize()

VOWEL = ph.VOWELS
CONSONANT = ph.CONSONANTS
PRIMARY_ACCENT = ph.ACCENT
SECONDARY_ACCENT = ph.SECONDARY_ACCENT

VOWEL_FINAL = SIGSTAR + VOWEL
CONSONANT_FINAL = SIGSTAR + CONSONANT
IAMBIC = SIGSTAR + SECONDARY_ACCENT + SIGSTAR + PRIMARY_ACCENT + SIGSTAR
TROCHAIC = SIGSTAR + PRIMARY_ACCENT + SIGSTAR + SECONDARY_ACCENT + SIGSTAR

# To match against underlying templates where stress may not match
# that of surface pattern.
DEL_ACCENT = py.cdrewrite(
  py.cross(PRIMARY_ACCENT | SECONDARY_ACCENT, ""),
  "",
  "",
  SIGSTAR,
)

MATCHERS = {
  "VOWEL_FINAL": VOWEL_FINAL.optimize(),
  "CONSONANT_FINAL": CONSONANT_FINAL.optimize(),
  "IAMBIC": IAMBIC.optimize(),
  "TROCHAIC": TROCHAIC.optimize(),
} | {
  k: (t.TEMPLATES[k] @ DEL_ACCENT).project("output").optimize()
  for k in t.TEMPLATES if k.startswith("S_")
}


def classify_form(form: str) -> Dict[str, bool]:

  def _match(form, template):
    if (form @ template).num_states():
      return True
    elif (form @ DEL_ACCENT @ template).num_states():
      return True
    return False

  return {m: _match(form, MATCHERS[m]) for m in MATCHERS}
