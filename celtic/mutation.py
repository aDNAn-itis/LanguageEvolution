# Description of Celtic lenition (Irish "séimhiú", Welsh "treiglad meddal")
# following
#
# Jaskuła, Krzysztof, 2006, Ancient Sound Changes and Old Irish Phonology,
# Wydawnictwo KUL, Lublin.
#
# Here is the issue.
#
# Proto-Celtic is assumed to have word-internal frication of voiced stops. So at
# that stage we would have
#
# esjo # gwidija:
#
# as
#
# esjo # gwiðija:
#
# Now we assume that the word "gwidija" is "gwiðija" in all cases, with the original
# "tegos" gone.
#
# Then in Proto-Insular we get this extending to word-initial positions after
# vowels:
#
# esjo # ɣwiðija:
#
# But here we have an alternation since in non-vowel cases we still have
# gwiðija.
#
# The question is once the phonetic environment was lost, assuming the rule was
# initially phonetic, why did the rule not cease to operate? Why was it retained
# and reanalyzed rather than simply dying out---or alternately spreading to
# cases where the preceding word became vowel final due to sound changes?
# Presumably with some non-zero probability, that could have indeed happened.
#
# Extension to consonant stems, e.g. an nathair mhór, an chathair mhór for /r/
# stems.
import core.phonology.phonemes as phonemes
import pynini as py

from collections import defaultdict
from core.phonology.phonrules import Cascade, Rule
from core.phonology.rule_library import d, i, a, t, u, I
from celtic.morphosyntax import FEATS, FEM_SG, FEM_PL, MAS_SG, MAS_PL
from typing import Dict, Sequence, Tuple

SIG = phonemes.SIGMA
SIGSTAR = py.closure(SIG)

V = u(phonemes.VOWELS, "ī", "ū", "ē", "ā")
MB = a(phonemes.MORPH_BOUNDARY)
WB = a(phonemes.WORD_BOUNDARY)
C = u(*(phonemes.CONSONANT_LIST + ["ṽ", "L", "r", "R", "N", "ɸ", "ʷ"]))
SON = u(a("l"), "r", "w", "j")

VSTOP_LENITION = u(t("b", "v"), t("m", "ṽ"), t("d", "ð"), t("g", "ɣ"))
S_LENITION = t("s", "h")
P_FRICATION = t("p", "f")

# Note that /p/ was not part of Q-Celtic until it was reintroduced via borrowing
# from Latin, but we assume that the statement of unvoiced stop frication would
# have been at the feature level so that once /p/ was borrowed, it would
# automatically be treated like other unvoiced stops.
USTOP_FRICATION = u(
  t("t", "θ"),
  t("k", "x"),
  t("w", ""),
  t("f", ""),
  P_FRICATION,
)
USTOP_VOICING = u(t("p", "b"), t("t", "d"), t("k", "g"))
FORTITION = u(t("l", "L"), t("r", "R"), t("n", "N"))
PC_ENV = V + MB.ques, MB.ques + u(V, SON)

## PROTO CELTIC
PROTO_CELTIC = Rule(
  VSTOP_LENITION,
  PC_ENV[0],
  PC_ENV[1],
  SIGSTAR,
  "Proto-Celtic",
)

## INSULAR CELTIC
# Generalizations in Insular Celtic:
#
# Added lenition of /s/ -> /h/
# De-fortition of /L/ -> /l/, /R/ -> /r/ and /N/ -> /n/
# Application across word boundaries
IC_CHANGE = u(VSTOP_LENITION, S_LENITION, I(FORTITION))
IC_ENV = V + FEATS.ques + (u(MB, WB)).ques, MB.ques + u(V, SON)
INSULAR_CELTIC = Rule(
  IC_CHANGE,
  IC_ENV[0],
  IC_ENV[1],
  SIGSTAR,
  "Insular-Celtic",
)

## GOIDELIC BRANCH
GOIDELIC_GENERIC = Rule(
  u(t("kʷ", "k"), t("gʷ", "g"), t("w", "f"), d("ɸ")),
  "",
  "",
  SIGSTAR,
  "Goidelic-Generic",
)

GOIDELIC = Rule(
  u(USTOP_FRICATION),
  IC_ENV[0],
  IC_ENV[1],
  SIGSTAR,
  "Goidelic",
)

## BRYTHONIC BRANCH
## Other rules needed for the transformations to the daughter languages.
BRYTHONIC_GENERIC = Rule(
  u(t("kʷ", "p"), t("gʷ", "b"), t("w", "gw"), d("ɸ")),
  "",
  "",
  SIGSTAR,
  "Brythonic-Generic",
)

BRYTHONIC = Rule(
  u(USTOP_VOICING),
  IC_ENV[0],
  IC_ENV[1],
  SIGSTAR,
  "Brythonic",
)

################################################################################
##
## MORPHOLOGY
##
## Mock endings

OSTEM_SG = "+os"
OSTEM_PL = "+i"
ASTEM_SG = "+a"
ASTEM_PL = "+as"
CSTEM_SG = "+"
CSTEM_PL = "+es"

## Real endings
REAL_ENDINGS = u(
  *[
    "+ās",
    "+s",
    "+ū",
    "+os",
    "+ā",
    "+oi",
    "+is",
    "+es",
    "+ūs",
    "+īs",
    "+us",
    "+ī",
  ]
)

ENDINGS = u(OSTEM_SG, ASTEM_SG, OSTEM_PL, ASTEM_PL, CSTEM_PL, REAL_ENDINGS)

## Apocope rule in late Celtic
APOCOPE = Rule(
  t(ENDINGS, "+"),
  "",
  FEATS.ques + (WB | "[EOS]"),
  SIGSTAR,
  "Apocope",
)

DELFEATS = Rule(d(FEATS), "", "", SIGSTAR, "DelFeats")

## Features for matching for decision tree
MATCHERS = {
  "VOWEL_FINAL": SIGSTAR + V + FEATS.ques,
  "CONSONANT_FINAL": SIGSTAR + C + FEATS.ques,
  "FemSg" : SIGSTAR + FEM_SG,
  "MasSg" : SIGSTAR + MAS_SG,
  "FemPl" : SIGSTAR + FEM_PL,
  "MasPl" : SIGSTAR + MAS_PL,
}


def classifier(form: str) -> Dict[str, bool]:

  def _match(form, template):
    if (form @ template).num_states():
      return True
    return False

  return {m: _match(form, MATCHERS[m]) for m in MATCHERS}


## Mock phonology for artificial stems only.

PRIMARY_CONSONANTS = list("pbtdkgfmnhjwl")

C = u(*PRIMARY_CONSONANTS)

PRIMARY_VOWELS = ["a", "e", "i", "o", "u"]
V = u(*PRIMARY_VOWELS)

CVCVC = ((C.ques + V).ques + C.ques + V + C).optimize()

## Needed for YAML and DecisionTreeSimplify compression class

def _firstchar(x):
  if x.startswith("kʷ"):
    return "kʷ"
  if x.startswith("gʷ"):
    return "gʷ"
  return x[0]


# TODO(rws): This is very ad-hoc but we need some way to indicate that some
# changes, such as across-the-board historical changes from proto-Celtic to the
# daughter languages are not counted as mutation. The better way would be to
# apply the latter changes to the affixes as the system develops and have the
# new base forms of the affixes reflect such changes.
def mutation_change(proto, daughter) -> Tuple[str, str, bool]:
  valid = True
  # TODO(rws): Not that this matters for now, but these probably should return
  # the first part of the daughter in the first position since in each case the
  # point is that the PC segment has changed.  In the case of /ɸ/ that should
  # probably be ""
  if proto.startswith("kʷ") and daughter.startswith("k"):
    valid = False
  if proto.startswith("gʷ") and daughter.startswith("g"):
    valid = False
  if proto.startswith("w") and daughter.startswith("f"):
    valid = False
  if proto.startswith("ɸ") and not daughter.startswith("ɸ"):
    valid = False
  if proto.startswith("kʷ") and daughter.startswith("p"):
    valid = False
  if proto.startswith("gʷ") and daughter.startswith("b"):
    valid = False
  if proto.startswith("w") and daughter.startswith("gw"):
    valid = False
  if _firstchar(proto) == _firstchar(daughter):
    valid = True
  return _firstchar(proto), _firstchar(daughter), valid
