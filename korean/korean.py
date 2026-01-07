# Details from Lee & Ramsey

# p. 164:

# The incorporation of the nominative particle -i into a low-pitched syllable
# produced a rising tone

# p. 187:

# Nominative In Middle Korean, the particle used to mark subjects was i. After
# consonants, the particle was realized phonologically as /i/; following a
# syllable ending in a vowel, it was reduced to the semivowel /y/ and
# incorporated into the syllable as an offglide. When used as an offglide, /i/
# affected the tone of a low-pitched syllable, causing it to gain a rising
# tone. When the syllable was already tonic, however, i produced no change in
# pitch.

import core.phonology.phonemes as phonemes
import pynini as py

from collections import defaultdict
from copy import deepcopy
from core.phonology.phonemes import MORPH_BOUNDARY
from core.phonology.phonrules import Cascade, Rule
from core.phonology.rule_library import d, i, a, t, u, I
from typing import Dict, Sequence, Tuple

SIG = phonemes.SIGMA
SIGSTAR = py.closure(SIG)

CONSONANTS = u(*"cghklmnpstz")

ATONIC = u(*"aeiou")
LOW = u(*"àèìòù")
HIGH = u(*"áéíóú")
RISING = u(*"ǎěĕǐǒǔ")
OFFGLIDE = u(*"wy")

VOWELS = u(ATONIC, LOW, HIGH, RISING, OFFGLIDE)

# Gliding of nominative marker í". We keep the í so that the tree rule can have
# a consistent input.
GLIDING = t("+í", "y+í")

COALESCE = u(
  HIGH,
  RISING,
  u(*[t(i, o) for i, o in zip("aeiou", "ǎěǐǒǔ")]),
  u(*[t(i, o) for i, o in zip("àèìòù", "ǎěǐǒǔ")]),
)

IS = u(*"iìǐí")
FRONT = u(*"eèěĕéiìǐí")

DEL_Y = py.cdrewrite(d("y"), IS, "", SIGSTAR)

OFFGLIDING = Rule(
  (COALESCE + d("y").ques + GLIDING) @ DEL_Y,
  "",
  "",
  SIGSTAR,
  "Offgliding",
)

# Introduce -ka in cases where the -i has been completely assimilated to the
# base.
# ASSIMILATED_CONTEXTS = u(
#   "ǎy", "áy", "ěy", "éy", "ǐ", "í", "ǒy", "óy", "ǔy", "úy"
# )

KA = Rule(
  t("í", "ka"),
  "í+",
  "[EOS]",
  SIGSTAR,
  "Ka"
)

MATCHERS_FINE = {
  "I_FINAL": SIGSTAR + "í" + a("+").ques,
  "ANY_I_FINAL": SIGSTAR + IS + a("+").ques,
  "FRONT_FINAL": SIGSTAR + FRONT + a("+").ques,
  "VOWEL_FINAL": SIGSTAR + VOWELS + a("+").ques,
  "CONSONANT_FINAL": SIGSTAR + CONSONANTS + a("+").ques,
}

MATCHERS_BROAD = deepcopy(MATCHERS_FINE)
del MATCHERS_BROAD["I_FINAL"]

MATCHERS_BROADER = deepcopy(MATCHERS_BROAD)
del MATCHERS_BROADER["ANY_I_FINAL"]

MATCHERS_BROADEST = deepcopy(MATCHERS_BROADER)
del MATCHERS_BROADEST["FRONT_FINAL"]


class Classifier:
  def __init__(self, matchers: Dict[str, py.FstLike]):
    self.matchers = matchers

  def __call__(self, form):
    def _match(form, template):
      if (form @ template).num_states():
        return True
      return False
    return {m: _match(form, self.matchers[m]) for m in self.matchers}


classifier_fine = Classifier(MATCHERS_FINE)
classifier_broad = Classifier(MATCHERS_BROAD)
classifier_broader = Classifier(MATCHERS_BROADER)
classifier_broadest = Classifier(MATCHERS_BROADEST)


def nominative_change(inp, out) -> Tuple[str, str, bool]:
  return inp, out, True


def splitter(s):
  return s.split(MORPH_BOUNDARY)


def assembler(s1, s2):
  return f"{s1}{MORPH_BOUNDARY}{s2}"


def replacer(env, tar, i, changes, seq, assembler) -> None:
  seq.append(assembler(env, "ka"))
