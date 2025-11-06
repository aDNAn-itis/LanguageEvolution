## Empirical Stem Alternations in Sanskrit (WIP)


### Overview
This note summarises a brief analysis of Sanskrit stem alternations using stem-alternation signatures.

- We ingest paradigms from `UniMorph` filter for nouns with complete paradigms.
- We employ a rule-based system to compute the stem for each inflected form given the lemma and feature bundle.
- We visualise signature distributions.

### What this repo can do
- Compute primitive statistics on the unimorph (`san2') nouns dataset.
- Compute stem alternation patterns.
- Compute the stem alternation distribution.
- Plot the stem alternation distribution.
- Compute basic statistics on the stem alternation distribution.

Quick examples:
```bash
python -m eda.sanskrit_nouns.inspect_input \
  --in eda/sanskrit_nouns/data/san2_nouns.tsv \
  --out eda/sanskrit_nouns/results/tables/san2/inspect_summary.json

python -m eda.sanskrit_nouns.pipeline \
  --in eda/sanskrit_nouns/data/san2_nouns.tsv \
  --tables eda/sanskrit_nouns/results/tables/san2 \
  --figs eda/sanskrit_nouns/results/figs/san2

python -m eda.sanskrit_nouns.inspect_results \
  --in eda/sanskrit_nouns/results/tables/san2/signatures_san2.csv  \ 
  --out eda/sanskrit_nouns/results/tables/san2/inspect_summary.json \
  --top_n 10
```

### Notes and observations
- The dataset of nouns has ~2 million inflected forms.
- Roughly 20 thousand have a complete paradigm.
- There is some variation in the orthography conventions we have not fully accounted for.
- Sanskrit nouns are defined by declensions. We have focussed on "regular" declensions in the sense that the rules for generating them from a stem are well-defined. 
- Sanskrit nouns are formed by adding the exponent followed by internal sandhi, which mutates the boundary between the stem and the exponent.
- We employ a simple rule-based system of removing a specified substring from the inflected form, and adding on a specified string. This is meant to be an inverse function for recovering the stem from the inflected form. 
- The argument of CM is that we observe regular stem allomorphy (i.e. the presence of stem alternants) that can not be accounted for by the usual rules of morphology. Hence we should see signatures with no regularity when it comes to declensions.
- Inspecting the top 3 signature distribution patterns we have the following:
0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0-0 | total=16174 | a-stem-masc=8018 (0.50), a-stem-neut=6857 (0.42), ā-stem-fem=1094 (0.07), u-stem-fem=133 (0.01), u-stem-neut=62 (0.00)
0-0-1-0-0-1-0-0-0-0-0-0-0-0-0-2-0-0-2-3-0-0-3-0 | total=602 | i-stem-masc=348 (0.58), u-stem-masc=243 (0.40), ī-stem-fem-reg=11 (0.02)
0-0-1-0-0-1-0-0-1-0-0-2-0-0-3-1-0-3-1-4-0-0-4-0 | total=552 | in-stem-masc=467 (0.85), t-stem-masc=65 (0.12), c-stem-fem=20 (0.04)
- It is striking how little variation there is. 
- It is likely that the highly irregular stem alternation patterns are merely due to errors in the inverse function specification.
- Clear error signs are the lack of i-stem-masc, u-stem-masc, in-stem-masc, t-stem-masc, c-stem-fem, i-stem-fem, etc.