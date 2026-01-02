"""Construct word lists w/ varying proportions of consonant stem nouns.
"""
import random

from absl import app
from absl import flags


LEGAL_PHONES = [
  "i", "ū", "e", "r", "k", "ī", "m", "ē", "ʷ", "o",
  "z", "w", "x", "u", "n", "d", "y", "ā", "a", "v",
  "g", "l", "b", "t", "ɸ", "s",
]

MUTATION_PHONES = ["p", "t", "k", "kʷ", "b", "d", "g", "m", "s", "w"]


def lcp(toks):
  minlen = min([len(t) for t in toks])
  pref = ""
  for i in range(minlen):
    char_at = set()
    for t in toks:
      char_at.add(t[i])
    if len(char_at) > 1:
      break
    pref += list(char_at)[0]
  return pref


def clean_endings(word):
  word = word.replace("ā-/", "-ā/")
  word = word.replace("ā-s/", "-ās/")
  word = word.replace("o-i/", "-oi/")
  word = word.replace("o-s/", "-os/")
  word = word.replace("-anes/", "an-es/")
  word = word.replace("-arenes/", "aren-es/")
  word = word.replace("-des/", "d-es/")
  word = word.replace("-ens/", "en-s/")
  word = word.replace("-enā/", "en-ā/")
  word = word.replace("-eres/", "er-es/")
  word = word.replace("-es/", "-es/")
  word = word.replace("-ges/", "g-es/")
  word = word.replace("-is/", "-is/")
  word = word.replace("-iyās/", "iy-ās/")
  word = word.replace("-kes/", "k-es/")
  word = word.replace("-nās/", "n-ās/")
  word = word.replace("-oi/", "-oi/")
  word = word.replace("-ones/", "on-es/")
  word = word.replace("-os/", "-os/")
  word = word.replace("-otes/", "ot-es/")
  word = word.replace("-owes/", "ow-es/")
  word = word.replace("-res/", "r-es/")
  word = word.replace("-s/", "-s/")
  word = word.replace("-ts/", "t-s/")
  word = word.replace("-us/", "-us/")
  word = word.replace("-uses/", "us-es/")
  word = word.replace("-uwes/", "uw-es/")
  word = word.replace("-wūs/", "w-ūs/")
  word = word.replace("-xs/", "x-s/")
  word = word.replace("-ā/", "-ā/")
  word = word.replace("-ādes/", "ād-es/")
  word = word.replace("-ākes/", "āk-es/")
  word = word.replace("-ārū/", "ār-ū/")
  word = word.replace("-ās/", "-ās/")
  word = word.replace("-āus/", "ā-us/")
  word = word.replace("-ī/", "-ī/")
  word = word.replace("-īr/", "īr-/")
  word = word.replace("-īs/", "-īs/")
  word = word.replace("-īus/", "ī-us/")
  word = word.replace("-ū/", "-ū/")
  word = word.replace("-ūr/", "ūr-/")
  word = word.replace("-ūs/", "-ūs/")
  word = word.replace("-ūts/", "ūt-s/")
  word = word.replace("-ūxs/", "ūx-s/")
  word = word.replace("-ɸes/", "ɸ-es/")
  return word.replace("-", "+", 1)


def make_noun(w, c, g, p):
  c = c.replace("nom_sin", "sg").replace("nom_plu", "pl")
  w = f"{w[:len(p)]}-{w[len(p):]}"
  w = f"{w}/{g}-{c}"
  return clean_endings(w)


def proclines():
  adjs = []
  c_stem_nouns = []
  v_stem_nouns = []
  with open("celtic/proto_celtic.tsv") as s:
    for line in s:
      toks = line.strip().split("\t")
      invalid = False
      words = []
      cats = []
      group = toks[0]
      gloss = toks[1]
      clas = toks[2]
      freq = int(toks[3])
      for tok in toks[4:]:
        word, cat = tok.split("/")
        word = word.lower()
        for c in word:
          if c not in LEGAL_PHONES:
            invalid = True
            break
        if invalid:
          break
        words.append(word)
        cats.append(cat)
      if invalid:
        continue
      if group == "A":
        pref = lcp(words)
        if pref:
          adjs.append(pref)
      else:
        if len(words) == 2:
          gen = group.replace("N-", "")
          pref = lcp(words)
          if clas in ["c-stem", "n-stem", "r-stem"]:
            c_stem_nouns.append(
              (
                freq,
                make_noun(words[0], cats[0], gen, pref),
                make_noun(words[1], cats[1], gen, pref),
              )
            )
          else:
            v_stem_nouns.append(
              (
                freq,
                make_noun(words[0], cats[0], gen, pref),
                make_noun(words[1], cats[1], gen, pref),
              )
            )
  nouns = [n[1] for n in v_stem_nouns + c_stem_nouns]
  nouns += [n[2] for n in v_stem_nouns + c_stem_nouns]
  endings = set([n.split("/")[0].split("+")[1] for n in nouns])
  c_stem_nouns.sort(reverse=True)
  v_stem_nouns.sort(reverse=True)
  needed = set(MUTATION_PHONES)
  adj_subset = []
  random.shuffle(adjs)

  def init(a):
    if a.startswith("kʷ"):
      return a[:2]
    else:
      return a[0]

  for a in adjs:
    # Keep the adjectives short
    if init(a) not in needed:
      continue
    if init(a) == "kʷ":
      if len(a) > 5:
        continue
    elif len(a) > 4:
      continue
    for n in needed:
      if init(a) == n:
        adj_subset.append(a)
        needed.remove(n)
        break
    if not needed:
      break
  return {
    "c_stem_nouns": c_stem_nouns,
    "v_stem_nouns": v_stem_nouns,
    "adjectives": adj_subset,
    "endings": endings,
  }


def main(unused_argv):
  random.seed(100)
  table = proclines()
  with open("celtic/endings.txt", "w") as stream:
    for s in table["endings"]:
      if s:
        stream.write(f"+{s}\n")
  with open("celtic/adjectives.txt", "w") as stream:
    for s in table["adjectives"]:
      stream.write(f"{s}+\n")
  num_c_stems = len(table["c_stem_nouns"])
  num_v_stems = len(table["v_stem_nouns"])
  len_balanced = num_c_stems * 2
  # Balanced to the real distribution
  with open("celtic/nouns_balanced.txt", "w") as stream:
    prop = len_balanced / (num_c_stems + num_v_stems)
    nouns = (
      table["c_stem_nouns"][:int(num_c_stems * prop)] +
      table["v_stem_nouns"][:int(num_v_stems * prop)]
    )
    nouns.sort(reverse=True)
    for _, s, p in nouns:
      stream.write(f"{s}\n{p}\n")
  # Biased to have an equal proportion of c-stems and v-stems
  with open("celtic/nouns_biased.txt", "w") as stream:
    nouns = table["c_stem_nouns"] + table["v_stem_nouns"][:num_c_stems]
    nouns.sort(reverse=True)
    for _, s, p in nouns:
      stream.write(f"{s}\n{p}\n")


if __name__ == "__main__":
  app.run(main)
