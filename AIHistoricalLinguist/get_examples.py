from analysis.lexicon_splitter import load_lexicon
from collections import defaultdict

import analysis.component_differences as cd
import glob

from absl import flags
from typing import Dict, Sequence, Tuple

MIN_COUNT = flags.DEFINE_integer(
  "min_count",
  -1,
  "Minimum count for a pattern --- helps remove bogus analyses",
)


def get_dialect_centroid_lexicons() -> Sequence[Dict[str, str]]:
  component_lexicons = cd.get_component_lexicons(cd.LEXICONS.value)
  component_distances = cd.build_distance_matrices(component_lexicons)
  centroids = cd.find_centroids(component_distances)
  _, centroid_agents = cd.compute_centroid_lexicons(
    centroids,
    component_distances,
    component_lexicons,
  )
  centroid_agents = [a.split("/")[0] for a in centroid_agents]
  all_paths = glob.glob(cd.LEXICONS.value)
  centroid_lexicons = []
  for path in all_paths:
    agent = "_".join(path.split("/")[-1].split("_")[:2])
    if agent in centroid_agents:
      centroid_lexicons.append(load_lexicon(path))
  return centroid_lexicons


def build_example_set(
    component_lexicon: Sequence[Dict[str, str]],
    items: Sequence[int]=[],
) -> Tuple[Sequence[str], Sequence[int]]:
  signature_stats = defaultdict(int)
  ending_stats = defaultdict(int)
  for elt in component_lexicon:
    signature_stats[elt["signature"]] += 1
    ending_stats[elt["endings"]] += 1
  v = len(component_lexicon)
  examples = []
  indices = []
  exnum = 0
  covered = set()
  for idx, elt in enumerate(component_lexicon):
    signature = elt["signature"]
    endings = elt["endings"]
    if signature_stats[signature] < MIN_COUNT.value:
      continue
    if ending_stats[endings] < MIN_COUNT.value:
      continue
    if items:
      if idx not in items:
        continue
    else:
      if signature in covered and endings in covered:
        continue
    forms = elt["forms"]
    sa_prop = signature_stats[signature] / v
    pa_prop = ending_stats[endings] / v
    examples.append(
      f"{exnum + 1}\t{signature}\t{sa_prop:0.2f}\t{pa_prop:0.2f}\t{forms}",
    )
    exnum += 1
    covered.add(signature)
    covered.add(endings)
    indices.append(idx)
  return examples, indices
