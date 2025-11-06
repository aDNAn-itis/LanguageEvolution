## Empirical Stem Alternations in Italian — Analysis Note

### Overview
This note summarises a brief analysis of Italian stem alternations using stem-alternation signatures.

- We ingest paradigms from `LeFFI` and `UniMorph` (optionally aligning UniMorph with WikiPron IPA), assemble present-tense bundles, and compute rule‑based stem sequences.
- We compare representations: IPA (with stress), IPA with stress removed, and orthography-only.
- We visualise signature distributions.

### What this repo can do
- Compute stem signatures for datasets (LeFFI, UniMorph): CLI `run-pipeline` or `compute-signatures`.
- Inspect signatures for individual lexemes when data are present: `python -m src.inspect --lemma ...` with `--orthographic` or `--strip-stress` as needed.
- Summarise distributions, i.e. plot frequency bars.

Quick examples (see `README.md` for full details):

```bash
# LeFFI, present12, IPA
run-pipeline --datasets leffi --slotset present12 \
  --leffi-root ./data/LeFFI --results-root ./results \
  --plot-labels-as-boxes --plot-label-box-size 8

# LeFFI, present12, IPA with stress stripped
run-pipeline --datasets leffi --slotset present12 \
  --leffi-root ./data/LeFFI --leffi-strip-stress --results-root ./results \
  --plot-labels-as-boxes --plot-label-box-size 8

# UniMorph+WikiPron IPA
run-pipeline --datasets unimorph --slotset present12 \
  --unimorph-path ./data/unimorph/ita.txt \
  --wikipron-path ./data/wikipron/ita_latn_broad.tsv \
  --results-root ./results --plot-labels-as-boxes --plot-label-box-size 8

# UniMorph orthography-only
run-pipeline --datasets unimorph --slotset present12 \
  --unimorph-path ./data/unimorph/ita.txt --unimorph-orth-only \
  --results-root ./results --plot-labels-as-boxes --plot-label-box-size 8
```

### Regenerated figures (present12)
All plots were regenerated with boxed signature labels for a shared visual idiom. Below we include both the frequency bar and the cumulative top‑K curve for each dataset/representation.

#### LeFFI — rulebased (IPA)
![LeFFI IPA — signature frequencies](results/figs/leffi/rulebased/present12/signature_frequencies.png)

#### LeFFI — rulebased_nostress (IPA, stress stripped)
![LeFFI IPA no‑stress — signature frequencies](results/figs/leffi/rulebased_nostress/present12/signature_frequencies.png)

#### UniMorph — rulebased (IPA via WikiPron)
![UniMorph IPA — signature frequencies](results/figs/unimorph/rulebased/present12/signature_frequencies.png)

#### UniMorph — rulebased_orth (orthography-only)
![UniMorph orth — signature frequencies](results/figs/unimorph/rulebased_orth/present12/signature_frequencies.png)


### Notes and observations
- LeFFI is high-quality data that is ideal for our particular question. UniMorphxWikiPron was meant to serve as validation and provide a route to doing similar analysis in a scalable way to other languages.
- However UniMorph×WikiPron coverage is limited for the present12 bundle (kept ≈ tens of lemmas) versus orthography‑only (kept ≈ 10k). This is because WikiPron itself has a gap in coverage.
- Found verbs where data appears to be present (e.g. partire) which nonetheless are not in the current dump. WikiPron refreshes its scrape of Wiktionary every 6 months so likely recent additions not captured.
- Attempted to scrape using WikiPron myself but could not get it to work.
- Given the poor coverage of WikiPron, attempted analysis using the orthographic representation of UniMorph. This gives obvious errors, such as abbaco and abbachi having different stems despite having the same stem at the phonetic level.
- Using the orthographic presentation leads to comparison issues with the LeFFI dataset. Hence explored using the LeFFI data with stress removed.
- Stripping stress in LeFFI changes some signatures; orthography‑only UniMorph behaves somewhat similarly to stress‑stripped IPA for many patterns.
- There are quite significant differences as well, so it is not clear that we can use the orthographic presentation in UniMorph as a substitute for the phonetic presentation.

### Inspecting individual lexemes
```bash
python -m src.inspect --lemma morire --dataset unimorph \
  --unimorph-path ./data/unimorph/ita.txt --slotset present12 --orthographic

python -m src.inspect --lemma partire --dataset leffi \
  --leffi-root ./data/LeFFI --slotset present12 --strip-stress
```


### Discussion: signature definition and sensitivity
Our signature encodes stem alternations by assigning a new integer each time a previously unseen stem appears as we scan slots in order (here, the present12 bundle). This makes the signature sensitive to surface representation. 

Stress is marked with ' and spaces separate stem and suffix.

Present Indicative

| Person | partire | udire | salire | morire |
|---|---|---|---|---|
| 1SG | p'art o | 'od o | s'alg o | mu'oi o |
| 2SG | p'art i | 'od i | s'al i | mu'or i |
| 3SG | p'art e | 'od e | s'al e | mu'or e |
| 1PL | part i'amo | ud i'amo | sal i'amo | mor i'amo |
| 2PL | part 'ite | ud 'ite | sal 'ite | mor 'ite |
| 3PL | p'art ono | 'od ono | s'alg ono | mu'oi ono |

Present Subjunctive

| Person | partire | udire | salire | morire |
|---|---|---|---|---|
| 1SG | p'art a | 'od a | s'alg a | mu'oi a |
| 2SG | p'art a | 'od a | s'alg a | mu'oi a |
| 3SG | p'art a | 'od a | s'alg a | mu'oi a |
| 1PL | part i'amo | ud i'amo | sal i'amo | mor i'amo |
| 2PL | part i'ate | ud i'ate | sal i'ate | mor i'ate |
| 3PL | p'art ano | 'od ano | s'alg ano | mu'oi ano |

#### Computed signatures for four lemmas (present12)


- partire
  - IPA: `[0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0]`
  - IPA (stress stripped): `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`

- udire
  - IPA: `[0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0]`
  - IPA (stress stripped): `[0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0]`

- salire
  - IPA: `[0, 1, 1, 2, 2, 0, 0, 0, 0, 2, 2, 0]`
  - IPA (stress stripped): `[0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0]`

- morire
  - IPA: `[0, 1, 1, 2, 2, 0, 0, 0, 0, 2, 2, 0]`
  - IPA (stress stripped): `[0, 1, 1, 2, 2, 0, 0, 0, 0, 2, 2, 0]`

In short: stress can unify otherwise distinct stem alternation signatures in IPA (e.g., partire), while removing stress distinguishes them. 
