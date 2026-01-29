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
import core.phonology.treerule as tr
import pynini as py

from collections import defaultdict
from copy import deepcopy
from core.phonology.phonrules import Cascade, Rule
from core.phonology.rule_library import d, i, a, t, u, I
from celtic.morphosyntax import FEATS, FEM_SG, FEM_PL, MAS_SG, MAS_PL
from typing import Dict, Optional, Sequence, Tuple

SIG = phonemes.SIGMA
SIGSTAR = py.closure(SIG)

V = u(phonemes.VOWELS, "ī", "ū", "ē", "ā")
MB = a(phonemes.MORPH_BOUNDARY)
WB = a(phonemes.WORD_BOUNDARY)
# % is a designated lenition symbol
C = u(*(phonemes.CONSONANT_LIST + ["ṽ", "L", "r", "R", "N", "ɸ", "ʷ", "%"]))
SON = u(a("l"), "r", "w", "j")


def _lenition(pairs):
  return u(*[t(i, o) for (i, o) in pairs])


VSTOP_LENITION_PAIRS = [("b", "v%"), ("m", "ṽ%"), ("d", "ð%"), ("g", "ɣ%")]
VSTOP_LENITION = _lenition(VSTOP_LENITION_PAIRS)

S_LENITION_PAIRS = [("s", "h%")]
S_LENITION = _lenition(S_LENITION_PAIRS)

# Note that /p/ was not part of Q-Celtic until it was reintroduced via borrowing
# from Latin, but we assume that the statement of unvoiced stop frication would
# have been at the feature level so that once /p/ was borrowed, it would
# automatically be treated like other unvoiced stops.
USTOP_FRICATION_PAIRS = [
  ("t", "θ%"), ("k", "x%"), ("f", "%"), ("p", "f%")
]
USTOP_FRICATION = _lenition(USTOP_FRICATION_PAIRS)

USTOP_VOICING_PAIRS = [("p", "b%"), ("t", "d%"), ("k", "g%")]
USTOP_VOICING = _lenition(USTOP_VOICING_PAIRS)

# For now this is not actually used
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

########################################################################
## Needed for YAML and DecisionTreeSimplify compression class
########################################################################

def _initial_lenition(s, which_outputs):
  for o in which_outputs:
    if s.startswith(o):
      return True
  return False


def mutation_class(s, which_inputs, which_outputs):
  if _initial_lenition(s, which_outputs):
    return "LENITED"
  elif s[0] in which_inputs:
    return "UNLENITED"
  else:
    return tr.OUT_OF_DOMAIN


def split_form(s, which_outputs):
  if _initial_lenition(s, which_outputs):
    s = s.split("%", 1)
    s[0] = s[0] + "%"
  else:
    s = [s[0], s[1:]]
  return s


def splitter(s):
  return s.split(phonemes.WORD_BOUNDARY)


def assembler(x, y):
  return f"{x}{phonemes.WORD_BOUNDARY}{y}"


_ENVIRONMENT_CLASSIFIER = tr.EnvironmentClassifier(
  {
    "VOWEL_FINAL": SIGSTAR + V + FEATS.ques,
    "CONSONANT_FINAL": SIGSTAR + C + FEATS.ques,
    "FemSg" : SIGSTAR + FEM_SG,
    "MasSg" : SIGSTAR + MAS_SG,
    "FemPl" : SIGSTAR + FEM_PL,
    "MasPl" : SIGSTAR + MAS_PL,
  }
)


def make_data_manipulator(pairs: Sequence[Tuple[str]]) -> tr.DataManipulator:
  inputs, outputs = [p[0] for p in pairs], [p[1] for p in pairs]
  environment_classifier = _ENVIRONMENT_CLASSIFIER
  replacer = tr.Replacer(
    base_class="UNLENITED",
    target_classifier=(
      lambda s: mutation_class(
        s,
        inputs,
        outputs,
      )
    ),
    target_target=lambda s: split_form(s, outputs)[0],
    target_assembler=lambda t, s: t + split_form(s, outputs)[1],
  )
  replacer.add_mapping(inputs, outputs, "LENITED")

  return tr.DataManipulator(
    environment_classifier=environment_classifier,
    splitter=splitter,
    assembler=assembler,
    replacer=replacer,
  )


INSULAR_LENITION_PAIRS = VSTOP_LENITION_PAIRS + S_LENITION_PAIRS
INSULAR_DATA_MANIPULATOR = make_data_manipulator(INSULAR_LENITION_PAIRS)

BRYTHONIC_LENITION_PAIRS = (INSULAR_LENITION_PAIRS + USTOP_VOICING_PAIRS)
BRYTHONIC_DATA_MANIPULATOR = make_data_manipulator(BRYTHONIC_LENITION_PAIRS)

GOIDELIC_LENITION_PAIRS = (INSULAR_LENITION_PAIRS + USTOP_FRICATION_PAIRS)
GOIDELIC_DATA_MANIPULATOR = make_data_manipulator(GOIDELIC_LENITION_PAIRS)
