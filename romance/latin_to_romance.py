# Implementation of Romance verb stem alternants for present tense, modeled
# somewhat on Italian.  The core insight from the literature is that the reason
# for the so-called N-shaped stem alternant distribution is the stress shift to
# the first and second person plural endings, resulting in two stem variants for
# most stems --- stressed and unstressed.  Further stem alternants, such as the
# -ire/-iscire and the vadere/ambulare alternation slotted in to that. But this
# implies in turn that certain phonological changes --- in particular the
# palatalization of -isc, could not have already taken place since if they had,
# then there would be *three* potential stem variants --- -isc without
# palatalization, -isc with palatalization, and -isc-less forms.

import pynini as py

from core.phonology.phonemes import MORPH_BOUNDARY as MB
from core.phonology.phonrules import Cascade, Rule
from core.phonology.rule_library import d, i, a, t, u, I
from pathlib import Path
from pynini.lib.byte import BYTE
from typing import Dict, Sequence, Tuple

SIGSTAR = py.closure(BYTE)


def _load_endings() -> Dict[str, Sequence[str]]:
  with open(Path(__file__).parent.resolve() / "endings.txt") as lp:
    table = dict([line.strip().split() for line in lp.readlines()])
  for e in table:
    table[e] = table[e].split(",")
  return table


_ENDINGS = _load_endings()
FEATS = [
  "1sg-pres", "2sg-pres", "3sg-pres", "1pl-pres", "2pl-pres", "3pl-pres",
  "1sg-impf", "2sg-impf", "3sg-impf", "1pl-impf", "2pl-impf", "3pl-impf",
]


def _build_ending_rules() -> Rule:
  trans = []
  for i, feat in enumerate(FEATS):
    for clas in _ENDINGS:
      trans.append(
        t(
          f"/{clas}{MB}{feat}",
          f"{MB}{_ENDINGS[clas][i]}",
        )
      )
  return Rule(
    u(*trans),
    "",
    "",
    SIGSTAR,
    "Latin endings",
  )


LATIN_ENDINGS_RULE = _build_ending_rules()


def verb_form(verb: str, feat: str):
  return LATIN_ENDINGS_RULE.tostring(f"{verb}{MB}{feat}")

## Map from Latin endings to Early Romance ... preserving the approximate vowel
## position in the case of the second singular.

_INITIAL_ENDINGS_MAP = [
  t("ant", "ano"),
  t("unt", "ono"),
  t("ent", "ono"),
  t("atis", "`ate"),
  t("ātis", "`ate"),
  t("itis", "`ite"),
  t("ītis", "`ite"),
  t("etis", "`ete"),
  t("ētis", "`ete"),
  t(f"{MB}tis", f"{MB}`ite"),
  t("amus", "`amo"),
  t("āmus", "`amo"),
  t("emus", "`emo"),
  t("ēmus", "`emo"),
  t("imus", "`imo"),
  t("īmus", "`imo"),
  t(f"{MB}mus", f"{MB}`amo"),
  t("at", "a"),
  t("et", "e"),
  t("it", "e"),
  t(f"{MB}t", f"{MB}e"),
  t("as", "as"),
  t("ās", "as"),
  t("es", "es"),
  t("ēs", "es"),
  t("is", "is"),
  t("īs", "is"),
  t(f"{MB}s", f"{MB}is"),
  t(f"{MB}abam", f"{MB}`avo"),
  t(f"{MB}abas", f"{MB}`avas"),
  t(f"{MB}abat", f"{MB}`ava"),
  t(f"{MB}abamus", f"{MB}av`amo"),
  t(f"{MB}abatis", f"{MB}av`ate"),
  t(f"{MB}abant", f"{MB}`avano"),
  t(f"{MB}ebam", f"{MB}`evo"),
  t(f"{MB}ebas", f"{MB}`evas"),
  t(f"{MB}ebat", f"{MB}`eva"),
  t(f"{MB}ebamus", f"{MB}ev`amo"),
  t(f"{MB}ebatis", f"{MB}ev`ate"),
  t(f"{MB}ebant", f"{MB}`evano"),
  t(f"{MB}iebam", f"{MB}i`evo"),
  t(f"{MB}iebas", f"{MB}i`evas"),
  t(f"{MB}iebat", f"{MB}i`evat"),
  t(f"{MB}iebamus", f"{MB}iev`amo"),
  t(f"{MB}iebatis", f"{MB}iev`ate"),
  t(f"{MB}iebant", f"{MB}i`evano"),
]


ROMANCE_ENDINGS_RULE = Rule(
  u(*_INITIAL_ENDINGS_MAP),
  "",
  "[EOS]",
  SIGSTAR,
  "Romance endings",
)

## Phonological/spelling rules

VELARS_RULE = Rule(
  u(t("c", "k"), t("qu", "kw")),
  "",
  "",
  SIGSTAR,
  "Velars",
)

_LENGTH_CHANGE = [
  t("ō", "o"),
  t("ā", "a"),
  t("ē", "e"),
  t("ī", "i"),
  t("ū", "u"),
]

LENGTH_RULE = Rule(
  u(*_LENGTH_CHANGE),
  "",
  "",
  SIGSTAR,
  "Length",
)

# Stress rules

V = u(*list("aeiou"))
C = u(*list("bcdfghjklmnpqrstvwxyzɲʒʎʃ"))

STRESS_RULE = Rule(
  t("", "`"),
  "",
  V + py.closure(C) + MB,
  SIGSTAR,
  "Stress",
)

DELETE_STRESS_RULE = Rule(
  t("`", ""),
  "",
  SIGSTAR + "`",
  SIGSTAR,
  "Delete stress",
)


# A few further cleanup rules to make it a bit more "Italian-like":

_LS = [
  t("kl", "kj"),
  t("gl", "gj"),
]

L_GROUPS_RULE = Rule(
  u(*_LS),
  "",
  "",
  SIGSTAR,
  "L groups",
)

# Random vowel and consonant changes

_RANDOM_CLEANUP = [
  t("a`u", "`o"),
  t("au", "o"),
  t("ns", "s"),
  t("bm", "mm"),
]

CLEANUP_RULE = Rule(
  u(*_RANDOM_CLEANUP),
  "",
  "",
  SIGSTAR,
  "Cleanup",
)

## Lexical change rules

_VADO = [
  f"vad{MB}ō",
  f"vad{MB}is",
  f"vad{MB}it",
  f"vad{MB}imus",
  f"vad{MB}itis",
  f"vad{MB}unt",
  f"vad{MB}iebam",
  f"vad{MB}iebās",
  f"vad{MB}iebat",
  f"vad{MB}iebāmus",
  f"vad{MB}iebātis",
  f"vad{MB}iebant",
]

_AMBULO = [
  f"ambul{MB}ō",
  f"ambul{MB}ās",
  f"ambul{MB}at",
  f"ambul{MB}āmus",
  f"ambul{MB}ātis",
  f"ambul{MB}ant",
  f"ambul{MB}abam",
  f"ambul{MB}abās",
  f"ambul{MB}abat",
  f"ambul{MB}abāmus",
  f"ambul{MB}abātis",
  f"ambul{MB}abant",
]


ROMANCE_CASCADE = Cascade(
  VELARS_RULE,
  LENGTH_RULE,
  ROMANCE_ENDINGS_RULE,
  L_GROUPS_RULE,
  STRESS_RULE,
  DELETE_STRESS_RULE,
  CLEANUP_RULE,
)

def _rc(f):
  return ROMANCE_CASCADE.tostring(f)


AMBULARE_RULE = Rule(
  u(*[t(_rc(v), _rc(a)) for (v, a) in zip(_AMBULO, _VADO)]),
  "[BOS]",
  "[EOS]",
  SIGSTAR,
  "Ambulare",
)

ANTI_AMBULARE_RULE = Rule(
  u(*[t(_rc(v), _rc(a)) for (v, a) in zip(_VADO, _AMBULO)]),
  "[BOS]",
  "[EOS]",
  SIGSTAR,
  "Anti-ambulare",
)


## NB: All of these have clear descendants in Italian that show the -isc
## alternation, with the exception of disquiro

ISC_STEMS = [
  "impart", "praesāg", "ērud",
  "farc", "ōrd", "barr", "grunn",
  "larg", "flōr", "disquīr",
]


def create_isc_augment() -> Sequence[Tuple[str, str]]:
  stems = ISC_STEMS
  verbs = []
  verbs_isc = []
  # The above verbs are all 3 or 3a, but in principle if during the evolution
  # affixes get borrowed across paradigms, we need to be prepared that these
  # will behave like other classes.
  for stem in stems:
    for tag in ["1", "1a", "2", "2a", "3", "3a", "4"]:
      verbs.append(f"{stem}/{tag}")
      verbs_isc.append(f"{stem}isc/3")
  iforms = []
  for v in verbs:
    for f in FEATS:
      vf = ROMANCE_CASCADE.tostring(verb_form(v, f))
      iforms.append(vf)
      iforms.append(vf.replace("`", ""))
  oforms = []
  for v in verbs_isc:
    for f in FEATS:
      vf = ROMANCE_CASCADE.tostring(verb_form(v, f))
      oforms.append(vf)
      oforms.append(vf.replace("`", ""))
  return zip(iforms, oforms)


ISC_AUGMENT_RULE = Rule(
  u(*[t(v, a) for (v, a) in create_isc_augment()]),
  "[BOS]",
  "[EOS]",
  SIGSTAR,
  "-isc augment",
)

# Deletes lexical stress, as in French
DESTRESS_RULE = Rule(d("`"), "", "", SIGSTAR, "Destress")


# Palatalization rules that simulate to some extent the palatalization that
# occurred in Italian. Note that this is not used in the current simulations.

PALATALS = [
  t("ni", "ɲi"),
  t("ggi", "ddʒi"),
  t("gi", "dʒi"),
  t("li", "ʎi"),
  t("ki", "tʃi"),
  t("kki", "ttʃi"),
  t("ge", "dʒe"),
  t("gge", "ddʒe"),
  t("ke", "tʃe"),
  t("kke", "ttʃe"),
  t(f"n{MB}i", f"ɲ{MB}i"),
  t(f"gg{MB}i", f"ddʒ{MB}i"),
  t(f"g{MB}i", f"dʒ{MB}i"),
  t(f"l{MB}i", f"ʎ{MB}i"),
  t(f"k{MB}i", f"tʃ{MB}i"),
  t(f"kk{MB}i", f"ttʃ{MB}i"),
  t(f"g{MB}e", f"dʒ{MB}e"),
  t(f"gg{MB}e", f"ddʒ{MB}e"),
  t(f"k{MB}e", f"tʃ{MB}e"),
  t(f"kk{MB}e", f"ttʃ{MB}e"),
  t("n`i", "ɲ`i"),
  t("gg`i", "ddʒ`i"),
  t("g`i", "dʒ`i"),
  t("l`i", "ʎ`i"),
  t("k`i", "tʃ`i"),
  t("kk`i", "ttʃ`i"),
  t("g`e", "dʒ`e"),
  t("gg`e", "ddʒ`e"),
  t("k`e", "tʃ`e"),
  t("kk`e", "ttʃ`e"),
  t(f"n{MB}`i", f"ɲ{MB}`i"),
  t(f"gg{MB}`i", f"ddʒ{MB}`i"),
  t(f"g{MB}`i", f"dʒ{MB}`i"),
  t(f"l{MB}`i", f"ʎ{MB}`i"),
  t(f"k{MB}`i", f"tʃ{MB}`i"),
  t(f"kk{MB}`i", f"ttʃ{MB}`i"),
  t(f"g{MB}`e", f"dʒ{MB}`e"),
  t(f"gg{MB}`e", f"ddʒ{MB}`e"),
  t(f"k{MB}`e", f"tʃ{MB}`e"),
  t(f"kk{MB}`e", f"ttʃ{MB}`e"),
]

PALATALIZATION_RULE = Rule(
  u(*PALATALS),
  "",
  "",
  SIGSTAR,
  "Palatalization",
)

SIBILATION_RULE = Rule(
  t("stʃ", "ʃ"),
  "",
  "",
  SIGSTAR,
  "Sibilation",
)

PALATALIZATION_CASCADE = Cascade(
  PALATALIZATION_RULE,
  SIBILATION_RULE,
)


def create_isc_classes(m):
  return [0 if s.split("/")[0] in ISC_STEMS else -1 for s in m.stem_list]
