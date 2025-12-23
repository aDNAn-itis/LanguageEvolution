import core.phonology.phonrules as phonrules
import core.forms.synonyms as synonyms
from .utils import rem_accent, stem_and_affix, make_form
from core.phonology.phonemes import MORPH_BOUNDARY

from typing import Sequence, Tuple


class StringIndex:
    def __init__(self):
        self.idx = 0
        self.strings = {}

    def __getitem__(self, s):
        if s not in self.strings:
            self.strings[s] = self.idx
            self.idx += 1
        return self.strings[s]


def strings_to_signature(strings: Sequence[str]) -> Tuple[int]:
    """Converts a sequence of strings into a signature.

    For example:
      ["foo", "bar", "baz", "foo"] --> (0, 1, 2, 0)

    Args:
      strings: A sequence of strings.
    Returns:
      A tuple of indices.
    """
    si = StringIndex()
    return tuple([si[s] for s in strings])


class WordForms:
    """Class for holding inflected forms of one stem."""

    def __init__(
            self,
            stem: str,
            affixes: Sequence[str],
            stem_prob: float,
            forms: Sequence[str],
            affix_probs: Sequence[float],
            cascade: phonrules.Cascade = None,
            cumulative: bool = False,
            boundary: str = MORPH_BOUNDARY,
    ):
        self.boundary = boundary
        self.nslots = len(affixes)
        assert self.nslots == len(affix_probs)
        tot = sum(affix_probs)
        if tot != 1:
            affix_probs = [p / tot for p in affix_probs]
        self.urstem = stem
        self.uraffixes = affixes
        self.stem_prob = stem_prob
        self.affix_probs = affix_probs
        self.forms = [""] * self.nslots if not forms else forms
        self.cascade = cascade
        self.stem_alternation_signature = None
        self.paradigm_pattern = None
        _ = self._initialize_forms(cumulative=cumulative)
        self._reset_sa_signature_and_paradigm_pattern()

    def _initialize_forms(
        self,
        set_forms=True,
        cumulative=False,
    ) -> Sequence[str]:
        forms = []
        for idx, affix in enumerate(self.uraffixes):
            if cumulative:
                form = self.forms[idx]
            else:
                form = make_form(self.urstem, affix, boundary=self.boundary)
            if self.cascade and self.cascade.num_rules:
                form = self.cascade.tostring(form)
            if set_forms:
                self.set_form(idx, form, False)
            forms.append(form)
        return forms

    def _reset_sa_signature_and_paradigm_pattern(self):
        stems_and_affixes = [stem_and_affix(s, boundary=self.boundary) for s in self.forms]
        self.paradigm_pattern = tuple([s[1] for s in stems_and_affixes])
        self.stem_alternation_signature = tuple(
            strings_to_signature(
                [rem_accent(stem_and_affix(s, boundary=self.boundary)[0]) for s in self.forms],
            )
        )

    @property
    def stem_alternation_signature_string(self):
        return synonyms.signature_to_string(
            self.stem_alternation_signature,
            add_one=False,
        )

    @property
    def paradigm_pattern_string(self):
        return ", ".join(self.paradigm_pattern)

    def set_form(self, idx, form, reset_signature=True):
        assert 0 <= idx < self.nslots
        self.forms[idx] = form
        if reset_signature:
            self._reset_sa_signature_and_paradigm_pattern()

    def set_forms(self, forms, reset_signature=True):
        assert len(forms) == self.nslots
        for idx, form in enumerate(forms):
            self.forms[idx] = form
        if reset_signature:
            self._reset_sa_signature_and_paradigm_pattern()

    # TODO(rws): This is not currently used, I believe, but should recheck if it
    # is to be used in the future.
    def predictable_forms(self) -> Sequence[bool]:
        ur_forms = self._initialize_forms(set_forms=False)
        return [u == v for u, v in zip(ur_forms, self.forms)]

    @classmethod
    def from_data(
            cls,
            stem: str,
            affixes: Sequence[str],
            forms: Sequence[str],
            stem_prob: float,
            affix_probs: Sequence[float],
            cascade: phonrules.Cascade = None,
            boundary: str = MORPH_BOUNDARY,
    ) -> "WordForms":
        """Construct a WordForms instance without recomputing forms.

        This bypasses phonological cascade application by directly installing
        the realized forms.
        """
        obj = cls.__new__(cls)
        obj.boundary = boundary
        obj.nslots = len(affixes)
        assert obj.nslots == len(affix_probs)
        tot = sum(affix_probs)
        if tot != 1:
            affix_probs = [p / tot for p in affix_probs]
        obj.urstem = stem
        obj.uraffixes = list(affixes)
        obj.stem_prob = float(stem_prob)
        obj.affix_probs = list(affix_probs)
        obj.forms = list(forms)
        obj.cascade = cascade
        obj.stem_alternation_signature = None
        obj.paradigm_pattern = None
        obj._reset_sa_signature_and_paradigm_pattern()
        return obj
