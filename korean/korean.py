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

# Tones may change before the nominative marker -í
POSSIBLE_TONE_CHANGE = u(
  HIGH,
  RISING,
  u(*[t(i, o) for i, o in zip("aeiou", "ǎěǐǒǔ")]),
  u(*[t(i, o) for i, o in zip("àèìòù", "ǎěǐǒǔ")]),
)

# Phonological changes with nominative marker -í
NOMINATIVE_I_CHANGE = POSSIBLE_TONE_CHANGE + a("y").ques + MORPH_BOUNDARY

# Nominative -í insertion: In order to keep a consistent input for the tree,
# this version does not delete the suffix even though it would actually merged
# with a preceding -i or changed to -y following a vowel. Thus for example
# "swayzǒ+í" would have become "swayzǒy".
NOMINATIVE_I = Rule(
  NOMINATIVE_I_CHANGE,
  "",
  "",
  SIGSTAR,
  "Nominative -í",
)

HIGH_FRONT = u(*"iìǐíy")
NON_HIGH_FRONT = VOWELS - HIGH_FRONT

# Surface form is derived by deleting the -í after a high front vowel or glide,
# or changing -í to -y after any other vowel.
SURFACE = Rule(
  u(
    HIGH_FRONT + MORPH_BOUNDARY + d("í"),
    NON_HIGH_FRONT + MORPH_BOUNDARY + t("í", "y"),
  ),
  "",
  "",
  SIGSTAR,
  "Surface",
)

# Note that this rule does not restore the correct base tone, though the tree
# will do that (since it doesn't know from tones).
KA = Rule(
  t(u("í", "", "y"), "ka"),
  HIGH_FRONT + MORPH_BOUNDARY,
  "[EOS]",
  SIGSTAR,
  "Nominative -ka"
)


class Classifier:
  def __init__(self, matchers: Dict[str, py.FstLike]):
    self.matchers = matchers

  def __call__(self, form):
    def _match(form, template):
      if (form @ template).num_states():
        return True
      return False
    return {m: _match(form, self.matchers[m]) for m in self.matchers}


classifier_fine = Classifier(
  {
    "HIGH_FRONT_FINAL": SIGSTAR + HIGH_FRONT,
    "VOWEL_FINAL": SIGSTAR + VOWELS,
    "CONSONANT_FINAL": SIGSTAR + CONSONANTS,
  }
)

classifier_broad =  Classifier(
  {
    "VOWEL_FINAL": SIGSTAR + VOWELS,
    "CONSONANT_FINAL": SIGSTAR + CONSONANTS,
  }
)


def nominative_change(inp, out) -> Tuple[str, str, bool]:
  # Coalesce the various surface allomorphs to "í"
  if out in ["í", "", "y"]:
    out = "í"
  return inp, out, True


def splitter(s):
  return s.split(MORPH_BOUNDARY)


def assembler(s1, s2):
  return f"{s1}{MORPH_BOUNDARY}{s2}"


def replacer(env, tar, i, changes, seq, assembler) -> None:
  seq.append(assembler(env, "ka"))
