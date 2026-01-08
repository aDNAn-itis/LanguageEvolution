"""Language utilities."""

import collections
import random

import pynini as py

from typing import Sequence


class Lexicon:
    """Container for lexicon."""

    def __init__(
        self,
        template: py.FstLike,
        other_templates: Sequence[py.FstLike] = [],
        forms: str = "",  # Path to lexicon of forms: overrides templates.
        length_balance: bool = False,
    ) -> None:
        self._template = template
        self._other_templates = other_templates
        if forms:
            self.load_forms(forms)
            return
        self._forms = list(self._template.paths().ostrings())
        for template in self._other_templates:
            self._forms.extend(list(template.paths().ostrings()))
        if length_balance:
            stats = collections.defaultdict(int)
            for f in self._forms:
                stats[len(f)] += 1
            max_cnt = max(stats.values())
            new_forms = []
            for f in self._forms:
                for _ in range(max_cnt // stats[len(f)]):
                    new_forms.append(f)
            self._forms = new_forms
        if not forms:  # Do not shuffle if we provide a lexicon!!!
            random.shuffle(self._forms)

    @property
    def forms(self) -> Sequence[str]:
        return self._forms

    def random(self, n: int = 100, reshuffle: bool = True) -> Sequence[str]:
        if reshuffle:
            random.shuffle(self._forms)
        return self._forms[:n]

    def load_forms(self, path: str):
        with open(path) as stream:
            self._forms = [w.strip() for w in stream.readlines()]

    def dump_forms(self, path: str):
        with open(path, "w") as stream:
            for form in self._forms:
                stream.write(f"{form}\n")


SYNONYM_IMAGE_WIDTH_TO_HEIGHT_RATIO = 1


def gen_relative_frequencies(
    affix_list: Sequence[str], sorted: bool = False
) -> Sequence[float]:
    """Generates relative frequencies for affixes.

    Args:
      affix_list: A list of affixes.
    Returns:
      A list of normalized probabilities.
    """
    lower = 10 ** (-1)
    result = [random.uniform(lower, 1.0) for _ in range(len(affix_list))]

    tot = sum(result)
    if sorted:
        result.sort(reverse=True)

    return [f / tot for f in result]
