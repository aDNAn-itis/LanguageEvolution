# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Various useful utilities."""
import itertools
import numpy as np

from collections.abc import Iterable
from core.phonology.phonemes import GAP_MARKER, MORPH_BOUNDARY, WORD_BOUNDARY
from scipy.stats import lognorm
from typing import Any, List, Tuple


def rem_accent(form):
    return form.replace('"', "").replace("'", "")


def stem_and_affix(form, deaccent=False, boundary=MORPH_BOUNDARY):
    try:
      prefixes, rest = form.split(GAP_MARKER)
    except ValueError:
      prefixes, rest = "", form
    try:
      stem, suffixes = rest.split(boundary, 1)
    except ValueError:
      stem, suffixes = rest, ""
    affixes = f"{prefixes}{GAP_MARKER}{suffixes}" if prefixes else suffixes
    if deaccent:
        stem, affixes = rem_accent(stem), rem_accent(affixes)
    return stem, affixes


def make_form(stem: str, affixes: str, boundary: str=MORPH_BOUNDARY):
    try:
      prefixes, suffixes = affixes.split(GAP_MARKER)
    except ValueError:
      prefixes, suffixes = "", affixes
    prefixes = f"{prefixes}{GAP_MARKER}" if prefixes else ""
    suffixes = f"{boundary}{suffixes}" if suffixes else ""
    return f"{prefixes}{stem}{suffixes}"


# From https://docs.python.org/3/library/itertools.html
def powerset(iterable: Iterable[Any]) -> List[Tuple[Any]]:
    """Powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3).

    Args:
      iterable: An iterable
    Returns:
      A list of tuples representing subsets.
    """
    s = list(iterable)
    return itertools.chain.from_iterable(
        [itertools.combinations(s, r) for r in range(len(s) + 1)],
    )


def p_from_inclusion_exclusion(probs: List[float], n: int) -> float:
    """Computes the probability of at least one of each of k items in n trials.

    The k items are represented by their probabilities, n is the number
    of trials, and we use the inclusion-exclusion principle to compute
    the probability of at least one element occurring.

    Args:
      probs: A list of probabilities
      n: number of trials
    Returns:
      probability of at least one of each of the k.
    """
    indices = list(range(len(probs)))
    power = sorted([c for c in powerset(indices) if c], key=lambda x: len(x))
    mul = 1
    length = 1
    prob = 0
    for c in power:
        if len(c) != length:
            mul = -mul
            length = len(c)
        prob += mul * (1 - sum([probs[i] for i in c])) ** n
    return 1 - prob


def zipf(n, alpha=1.1, beta=2.3) -> np.array:
    """Straightforward implemention of Zipf-Mandelbrot law.

    Args:
      n: desired number of terms
      alpha: Alpha in Z-M.
      beta: Beta in Z-M.
    Returns:
      n-length array normalized to probablities.
    """
    result = np.zeros(n)
    for r in range(n):
        result[r] = 1 / (r + beta) ** alpha
    return result / sum(result)


def log_normal(n, shape=0.95):
    """Log-normal distribution as alternative to scale-free network.

    See in particular:

    Broidel, A. and Clauset, A. 2019. "Scale-free networks are rare". Nature
    Communications.  https://doi.org/10.1038/s41467-019-08746-5.

    Args:
      n: desired number of terms
      s: sigma
    Returns:
      n-length array normalized to probablities.
    """
    array = sorted(lognorm.rvs(shape, size=n), reverse=True)
    return array / sum(array)
