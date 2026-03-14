"""New implementation of morphology, removing cruft.

Tools for assigning morphological patterns to paradigms and stem alternants.
"""

import core.phonology.phonrules as phonrules
# TODO(rws):
#
# The following is a temporary bandaid to address the issue that we can't
# deserialize a morphology that has been stored with rules that are NOT defined
# in core.phonology.phonrules. We need to figure out a clean solution for how to
# deal with additional rule sets.
#
# Also I'm not sure this is safe since mutation_2 may override mutation
import celtic.mutation
import celtic.mutation_2
import korean.korean
import korean.korean_2
import romance.latin_to_romance

import numpy as np
import math
from core.phonology.phonemes import MORPH_BOUNDARY, WORD_BOUNDARY
from collections import defaultdict
from typing import Callable, Sequence, Tuple, Union
import logging
import sys

from .utils import (
    stem_and_affix,
    make_form,
    zipf,
    p_from_inclusion_exclusion,
    rem_accent,
)
from core.forms.wordforms import WordForms
import core.forms.synonyms as synonyms

from typing import Dict, Optional, Sequence, Tuple, Union
import pynini as py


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


SYNONYM_IMAGE_WIDTH_TO_HEIGHT_RATIO = 1


class Morphology:
    """Container for morphology.

    Args:
      stem_list: A sequence of stems.
      affix_list: A sequence of affixes.
      cascade: A phonrules.Cascade of phonological rewrite rules.
      slot_frequences: Frequencies associated with each affix slot.
      origin_dialect_idx: Index of origin dialect.
      seed: Random seed.
      boundary: Boundary to use.
    """

    def __init__(
        self,
        stem_list: Sequence[str],
        affix_list: Sequence[str],
        slot_frequencies: Sequence[float],
        cascade: phonrules.Cascade,
        origin_dialect_idx: int = 0,
        seed: int = 0,
        boundary: str = MORPH_BOUNDARY,
    ) -> None:
        self.boundary = boundary
        self.word_forms = {}
        self.affix_list = affix_list
        self.stem_list = stem_list
        self.cascade = cascade
        self.origin_dialect_idx = int(origin_dialect_idx)
        tot_freq = sum(slot_frequencies)
        self.slot_probabilities = [f / tot_freq for f in slot_frequencies]
        self.stem_probabilities = zipf(len(stem_list))
        self.stem_to_probabilities = {}
        for s, p in zip(self.stem_list, self.stem_probabilities):
            if s not in self.stem_to_probabilities:
                self.stem_to_probabilities[s] = p
        self.freeze_phonology = False
        self.transfers = [0] * len(self.stem_list)
        self.stem_changes = [False] * len(self.stem_list)
        self._gen_forms()
        self._compute_signatures_and_paradigms()
        self.patterns = defaultdict(list)
        self.pattern_probability_mass = defaultdict(float)
        self.seed = seed
        self.lexemes_to_class = defaultdict(lambda: -1)
        self.class_to_lexemes = defaultdict(list)
        self._initialize_rng()

    def set_lexeme_classes(
            self,
            lexeme_classes_fn: Callable[["Morphology"], Sequence[int]],
    ):
        if lexeme_classes_fn is None:
            return
        lexeme_classes = lexeme_classes_fn(self) or []
        if not lexeme_classes:
            return
        assert len(lexeme_classes) == len(self.stem_list)
        self.lexemes_to_class.clear()
        self.class_to_lexemes.clear()
        for i, c in enumerate(lexeme_classes):
            if c > -1:
                self.lexemes_to_class[i] = c
        for i in self.lexemes_to_class:
            self.class_to_lexemes[self.lexemes_to_class[i]].append(i)

    def class_cohorts(self, stem_index: int):
        cohorts = self.class_to_lexemes[self.lexemes_to_class[stem_index]]
        return set([c for c in cohorts if c != stem_index])

    def _initialize_rng(self):
        self.rng = np.random.default_rng(seed=self.seed)

    def _gen_forms(self, cumulative: bool = False):
        for stem, stem_prob in zip(self.stem_list, self.stem_probabilities):
            forms = None
            if cumulative:  # Preserve the form:
                forms = self.word_forms[stem].forms
            self.word_forms[stem] = WordForms(
                stem=stem,
                stem_prob=stem_prob,
                affixes=self.affix_list,
                affix_probs=self.slot_probabilities,
                forms=forms,
                cascade=self.cascade,
                cumulative=cumulative,
                boundary=self.boundary,
            )

    def _compute_signatures_and_paradigms(self):
        self.signature_probs = defaultdict(float)
        self.signature_counts = defaultdict(int)
        self.signatures = []
        self.paradigm_probs = defaultdict(float)
        self.paradigm_counts = defaultdict(int)
        self.paradigms = []
        self.paradigm_names = {}
        for idx, stem in enumerate(self.stem_list):
            signature = self.word_forms[stem].stem_alternation_signature
            self.signature_probs[signature] += self.stem_probabilities[idx]
            self.signature_counts[signature] += 1
            self.signatures.append(signature)
            paradigm = self.word_forms[stem].paradigm_pattern_string
            self.paradigm_probs[paradigm] += self.stem_probabilities[idx]
            self.paradigm_counts[paradigm] += 1
            self.paradigms.append(paradigm)
        self.paradigm_names = {
            p: f"Paradigm {i}" for i, p in enumerate(self.paradigm_probs.keys())
        }

    def set_stem_list(self, new_stem_list: Sequence[str], gen_forms: bool = False):
        """Sets a new stemlist.

        Args:
          new_stem_list: A list of stems.
        """
        assert len(new_stem_list) == len(self.stem_list)
        self.stem_list = new_stem_list
        self.stem_to_probabilities = {
            s: p for s, p in zip(self.stem_list, self.stem_probabilities)
        }
        if gen_forms:
            self._gen_forms()

    def set_affix_list(
        self,
        new_affix_list: Sequence[str],
        gen_forms: bool = False,
    ):
        """Sets a new affix list.

        Does not reset the affix probabilities.

        Args:
          new_affix_list: A list of affixes.
        """
        assert len(new_affix_list) == len(self.affix_list)
        self.affix_list = new_affix_list
        if gen_forms:
            self._gen_forms()

    def set_cascade(self, cascade: phonrules.Cascade, cumulative: bool = False):
        """Sets a new rule cascade.

        Args:
           cascade: a phonrules.Cascade of phonological rewrite rules.
        """
        self.cascade = cascade
        self._gen_forms(cumulative=cumulative)
        self._compute_signatures_and_paradigms()

    def stem_alternation_signature(self, stem: Union[int, str]) -> Tuple[int]:
        """Returns the stem alternation signature for a particular stem.

        Args:
          stem: Either a stem position or a stem.
        Returns:
          A signature.
        """
        if type(stem) is int:
            stem = self.stem_list[stem]
        return self.word_forms[stem].stem_alternation_signature

    def threshold_slots(self, prob: float) -> float:
        tot = 0
        passing = 0
        for p1 in self.stem_probabilities:
            for p2 in self.slot_probabilities:
                if p1 * p2 > prob:
                    passing += 1
                tot += 1
        return passing / tot

    def prob_threshold_signature(
        self,
        stem: Union[int, str],
        prob: float,
    ) -> Tuple[int]:
        """Computes a signature with slots below prob set to -1.

        The intuition here is that if a probability of seeing a given form is very
        low, it is unlikely the learner will see it in training, and they may have
        to guess the form on analogy with other examples.

        Args:
          stem: Either a stem position or a stem.
          prob: A minimum probability for a cell.
        Returns:
          A signature with the slots below prob set to -1.
        """
        if type(stem) is int:
            stem = self.stem_list[stem]
        probs = defaultdict(float)
        stem_prob = self.stem_to_probabilities[stem]
        slot_probs = [stem_prob * ap for ap in self.slot_probabilities]
        new_signature = []
        for s, p in zip(self.stem_alternation_signature(stem), slot_probs):
            new_signature.append(s if p >= prob else -1)
        return tuple(new_signature)

    def paradigm_pattern(self, stem: Union[int, str]) -> Tuple[str]:
        """Computes the paradigm pattern, defined as the list of affixes for a stem.

        Args:
          stem: Either a stem position or a stem.
         Returns:
          Tuple of strings representing the affixes.
        """
        if type(stem) is int:
            stem = self.stem_list[stem]
        return self.word_forms[stem].paradigm_pattern

    def get_form(self, stem_index: int, affix_index: int) -> str:
        """Returns the form at stem_index / affix_index.

        Args:
          stem_index: stem index
          affix_index: affix index
        Returns:
          The form at that position.
        """
        assert stem_index < len(self.stem_list)
        assert affix_index < len(self.affix_list)
        stem = self.stem_list[stem_index]
        return self.word_forms[stem].forms[affix_index]

    def set_form(
        self,
        stem_index: int,
        affix_index: int,
        form: str,
        freeze_phonology: bool = True,
        record_transfer: bool = False,
        stem_change: bool = False,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
    ) -> None:
        """Sets the form at stem_index / affix_index.

        Args:
          stem_index: stem index
          affix_index: affix index
          form: new form
          freeze_phonology: set the freeze_phonology bit
          record_transfer: record the transfer in self.transfers
          stem_change: this transfer involves a stem change
          stem_form_is_target: the morphology borrows the stem form, rather than
            the form for this particular slot
          affix_form_is_target: the morphology borrows the affix form rather
            than the form for the affix for this particular stem alone
        """
        if freeze_phonology:
            self.freeze_phonology = True
        assert stem_index < len(self.stem_list)
        assert affix_index < len(self.affix_list)
        stem = self.stem_list[stem_index]

        if not (stem_form_is_target or affix_form_is_target):
            self.word_forms[stem].set_form(
                affix_index,
                form,
                reset_signature=True,
            )
        else:
            ur_stem, ur_affix = stem_and_affix(
                self.word_forms[stem].forms[affix_index], boundary=self.boundary,
            )
            new_stem, new_affix = stem_and_affix(form, boundary=self.boundary)
            if stem_form_is_target:
                for ai in range(len(self.affix_list)):
                    this_stem, this_affix = stem_and_affix(
                        self.word_forms[stem].forms[ai],
                        boundary=self.boundary,
                    )
                    if this_stem == ur_stem:
                        if ai == affix_index:
                            # Inherit the new affix in this case!!!
                            new_form = form
                        else:
                            new_form = make_form(
                                new_stem,
                                this_affix,
                                boundary=self.boundary,
                            )
                        self.word_forms[stem].set_form(
                            ai, new_form, reset_signature=True
                        )
            # If the new affix form A' is to replace the affix form A, do we
            # replace *all* instances of A, or just those occupying the same
            # slot? The former presumes that the hearer considers syncretic
            # forms to be the same affix. Let's go with that assumption for now,
            # but we may want to revisit this and parameterize the choice.
            if affix_form_is_target:
                for si, other_lexeme in enumerate(self.stem_list):
                    for ai in range(len(self.affix_list)):
                        this_stem, this_affix = stem_and_affix(
                            self.word_forms[other_lexeme].forms[ai],
                            boundary=self.boundary,
                        )
                        if this_affix == ur_affix and new_affix != ur_affix:
                            if si == stem_index and ai == affix_index:
                                # Inherit the new stem in this case!!!
                                new_form = form
                            else:
                                new_form = make_form(
                                    this_stem,
                                    new_affix,
                                    boundary=self.boundary,
                                )
                            self.word_forms[other_lexeme].set_form(
                                ai,
                                new_form,
                                reset_signature=True,
                            )

        self._compute_signatures_and_paradigms()
        if record_transfer:
            self.transfers[stem_index] += 1
            # Don't nix a True for this.
            if not self.stem_changes[stem_index]:
                self.stem_changes[stem_index] = stem_change

    def stem_affix_proportion(self, stem_index: int, form: str):
        """Prop. of slots associated w/ a particular form's stem and affixes.
        """
        nslots = len(self.affix_list)
        stem_count = 0
        affix_count = 0
        base_stem = self.stem_list[stem_index]
        stem, affix = stem_and_affix(form, self.boundary)
        for ai in range(nslots):
            this_stem, this_affix = stem_and_affix(
                self.word_forms[base_stem].forms[ai],
                boundary=self.boundary,
            )
            if this_stem == stem:
                stem_count += 1
            if this_affix == affix:
                affix_count += 1
        return stem_count / nslots, affix_count / nslots

    def set_signature(
        self,
        stem_index: int,
        new_signature: Tuple[int],
        compute_signatures: bool = True,
    ) -> None:
        """Sets the signature at a stem index.

        Args:
          stem_index: index into the stems
          new_signature: new signature to be associated with index
          compute_signatures: if true, recompute the signature-associated data
        """
        stem = self.stem_list[stem_index]
        word_form = self.word_forms[stem]
        old_signature = word_form.stem_alternation_signature
        old_sig_max = max(old_signature)
        if max(new_signature) > old_sig_max:
            msg = f"Warning: {new_signature} has more slots than {old_signature}"
            logging.info(msg)
        stems_and_affixes = [
            stem_and_affix(s, boundary=self.boundary) for s in word_form.forms
        ]
        idx_to_str = {
            i: b for i, b in zip(
                old_signature,
                [s[0] for s in stems_and_affixes],
            )
        }
        new_stems = [idx_to_str[min(idx, old_sig_max)] for idx in new_signature]
        new_forms = [
            make_form(b, a, boundary=self.boundary)
            for b, a in zip(
                new_stems,
                [s[1] for s in stems_and_affixes],
            )
        ]
        for idx, form in enumerate(new_forms):
            word_form.set_form(idx, form)
        if compute_signatures:
            self._compute_signatures_and_paradigms()

    def set_signatures(
        self,
        stem_indices: Sequence[int],
        new_signatures: Sequence[Tuple[int]],
    ) -> None:
        """Sets the signatures at stem indices.

        Args:
          stem_indices: indices into the stems
          new_signatures: new signatures to be associated with index
        """
        for stem_index, new_signature in zip(stem_indices, new_signatures):
            self.set_signature(
                stem_index,
                new_signature,
                compute_signatures=False,
            )
        self._compute_signatures_and_paradigms()

    def merge_paradigms(self, thresh=0.05) -> None:
        """Merges paradigms that are too rare with the most similar paradigms.

        Args:
           thresh: Minimum probability threshold to keep paradigm.
        """
        removals = set()
        for p in self.paradigm_probs:
            if self.paradigm_probs[p] < thresh:
                removals.add(p)

        def paradigm_signature_to_list(p):
            return [e.strip() for e in p.split(",")]

        def paradigm_dist(p1, p2):
            dist = 0
            p1 = paradigm_signature_to_list(p1)
            p2 = paradigm_signature_to_list(p2)
            assert len(p1) == len(p2)
            for i, e in enumerate(p1):
                if p2[i] != e:
                    dist += 1
            return dist

        replacements = {}
        for p1 in removals:
            best = None
            best_dist = sys.maxsize
            for p2 in self.paradigm_probs:
                if p2 in removals:
                    continue
                dist = paradigm_dist(p1, p2)
                if dist < best_dist:
                    best_dist = dist
                    best = p2
            replacements[p1] = best
        for stem in self.stem_list:
            paradigm = self.word_forms[stem].paradigm_pattern_string
            if paradigm in replacements:
                endings = paradigm_signature_to_list(replacements[paradigm])
                for ai, ending in enumerate(endings):
                    this_stem, _ = stem_and_affix(
                        self.word_forms[stem].forms[ai],
                        boundary=self.boundary,
                    )
                    self.word_forms[stem].set_form(
                        ai,
                        make_form(
                            this_stem,
                            endings[ai],
                            boundary=self.boundary,
                        ),
                        reset_signature=True,
                    )
        self._compute_signatures_and_paradigms()

    def all_forms(self) -> Sequence[Sequence[str]]:
        forms = []
        for entries in self.dump_lexicon():
            forms.extend(entries[3:])
        return forms

    def all_signatures(self) -> Sequence[Tuple[int]]:
        return [
            self.word_forms[s].stem_alternation_signature for s in self.stem_list
        ]

    def transferred(self, idx):
        return self.transfers[idx]

    # TODO: Not clear why this is needed as a class method. Should @ least be
    # static?
    def signature_from_slots(self, forms):
        return strings_to_signature(
            [stem_and_affix(
                f,
                deaccent=True,
                boundary=self.boundary,
            )[0] for f in forms],
        )

    def create_stem_alternate_patterns(self) -> synonyms.SynonymSystem:
        """Creates a SynonymSystem out of the stem alternate patterns.

        Returns:
          A synonyms.SynonymSystem
        """
        synsets = []
        for i, stem in enumerate(self.stem_list):
            targets_plus_environments = [
                stem_and_affix(
                    f,
                    deaccent=True,
                    boundary=self.boundary,
                ) for f in self.word_forms[stem].forms
            ]
            # Least probability of a given slot's form
            stem_prob = self.stem_probabilities[i]
            min_prob = min([stem_prob * p for p in self.slot_probabilities])
            synsets.append(
                synonyms.create_synonym_set(
                    targets_plus_environments,
                    border=True,
                    width_to_height_ratio=SYNONYM_IMAGE_WIDTH_TO_HEIGHT_RATIO,
                    min_prob=min_prob,
                )
            )
        return synonyms.SynonymSystem(
            *synsets, target_probabilities=self.stem_probabilities
        )

    # Alias for backwards compatibility
    def create_synonym_system(self) -> synonyms.SynonymSystem:
        return self.create_stem_alternate_patterns()

    # TODO(rws): This is used only language_test and could probably be removed.
    def update_from_synonym_system(self, synonym_system: synonyms.SynonymSystem):
        nstems = len(self.stem_list)
        assert nstems == len(synonym_system.synonym_sets)
        for stem_index in range(nstems):
            synonym_set = synonym_system.synonym_sets[stem_index]
            stem_forms = [""] * synonym_set.num_slots
            for idx, dist in enumerate(synonym_set.form_distribution):
                for offset in dist:
                    stem_forms[offset] = synonym_set.forms[idx]
            for affix_index, (s, a) in enumerate(zip(stem_forms, self.affix_list)):
                form = make_form(s, a, boundary=self.boundary)
                self.set_form(stem_index, affix_index, form)

    def update_from_new_signature(
        self,
        synonym_system: synonyms.SynonymSystem,
        old_signature: Tuple[int],
        new_signature: Tuple[int],
    ) -> None:
        """Updates the morphological patterns to use new in place of old signature.

        Args:
          synonym_system: a SynonymSystem
          old_signature: old signature to be replaced with new signature
          new_signature: new signature
        """
        ss = synonym_system.synonym_sets
        indices = [i for i in range(len(ss)) if ss[i].signature == old_signature]
        for i in indices:
            stem = self.stem_list[i]
            bases = []
            base_map = {}
            affixes = []
            for form in self.word_forms[stem].forms:
                base, affix = stem_and_affix(form, boundary=self.boundary)
                rbase = rem_accent(base)
                affixes.append(affix)
                if rbase not in bases:
                    bases.append(rbase)
                    base_map[rbase] = base
            new_forms = []
            for j, suf in zip(new_signature, affixes):
                new_forms.append(
                    make_form(base_map[bases[j]], suf, boundary=self.boundary)
                )
            self.word_forms[stem].set_forms(new_forms)
        msg = f"Updated morphology with {old_signature} -> {new_signature}"
        logging.info(msg)

    def stem_alternate_pattern_stats(self) -> Dict[str, Sequence[str]]:
        """Computes the set of patterns for the morphology, given a list of stems.

        Returns:
          A dictionary mapping patterns to lists of fully inflected forms
          that partake of those patterns.
        """
        self.patterns.clear()
        self.pattern_probability_mass.clear()
        for i, stem in enumerate(self.stem_list):
            signature = strings_to_signature(
                [
                    stem_and_affix(f, deaccent=True, boundary=self.boundary)[0]
                    for f in self.word_forms[stem].forms
                ],
            )
            signature = synonyms.signature_to_string(signature, add_one=False)
            forms = " ".join(self.word_forms[stem].forms)
            self.patterns[signature].append(forms)
            self.pattern_probability_mass[signature] += self.stem_probabilities[i]
        return self.patterns

    @property
    def pattern_shapes(self) -> Sequence[str]:
        return list(self.patterns.keys())

    def compute_stem_referrals(
        self,
        patterns: Optional[Sequence[str]] = None,
    ) -> Tuple[Sequence[Sequence[int]]]:
        """Computes rules of referral for stems.

        Args:
          patterns: Optional list of patterns for testing purposes only
           (default is to call without argument).
        Returns:
          The base slots, AKA `principal parts` from which other slots can
          be derived, and the full set of referral rules encoded as a
          sequence of sequences of integers, representing the offsets of
          slots in a same-stem equivalence class.
        """
        if not patterns:
            patterns = self.pattern_shapes
        implications = []
        accounted_for = set()
        if patterns:
            pattern_len = len(patterns[0])
            for i in range(pattern_len):
                if i in accounted_for:
                    continue
                same_as_i = [i]
                for j in range(i + 1, pattern_len):
                    if j in accounted_for:
                        continue
                    same = True
                    for pattern in patterns:
                        if pattern[i] != pattern[j]:
                            same = False
                            break
                    if same:
                        same_as_i.append(j)
                        accounted_for.add(j)
                implications.append(same_as_i)
        bases = [i[0] for i in implications]
        return bases, implications

    def estimate_corpus_for_coverage(
        self,
        principal_parts: Sequence[int],
        prob: float = 0.99,
    ) -> float:
        """Compute minimal length text for principal parts to appear at least once.

        In general we want to guarantee with at least a given probability.

        Args:
          principal_parts: list of principal parts.
          prob: minimum probability
        Returns:
          Integer representing the text length.
        """
        assert prob < 1.0, f"Prob {prob} is >= 1.0"
        probs = [self.slot_probabilities[p] for p in principal_parts]
        n = len(principal_parts)
        while True:
            p = p_from_inclusion_exclusion(probs, n)
            if p > prob:
                break
            n += 1
        return n

    def random_generation(self, n: int = 100) -> Sequence[Tuple[int, int, str]]:
        """Randomly generate from the morphology.

        Args:
          n: Number of forms to generate
        Returns:
          A sequence of tuples of the form (stem_index, affix_index, form)
        """
        result = []
        stem_indices = self.rng.choice(
            range(len(self.stem_list)),
            n,
            p=self.stem_probabilities,
        )
        affix_indices = self.rng.choice(
            range(len(self.affix_list)),
            n,
            p=self.slot_probabilities,
        )
        result = []
        return [
            (si, ai, self.word_forms[self.stem_list[si]].forms[ai])
            for si, ai in zip(stem_indices, affix_indices)
        ]

    def to_serializable(self) -> Dict:
        """Return a JSON-serializable snapshot of this morphology.

        Includes stems, affixes, slot probabilities, cascade rule names, and
        realized forms for each stem/slot to avoid recomputation on load.
        """
        forms = [self.word_forms[s].forms for s in self.stem_list]
        lexemes_to_class = list(self.lexemes_to_class.items())
        class_to_lexemes = list(self.class_to_lexemes.items())
        return {
            "stems": list(self.stem_list),
            "affixes": list(self.affix_list),
            "slot_probabilities": list(self.slot_probabilities),
            "cascade_rules": list(getattr(self.cascade, "rule_names", []) or []),
            "origin_dialect_idx": self.origin_dialect_idx,
            "forms": forms,
            "seed": self.seed,
            "boundary": self.boundary,
            "lexemes_to_class": lexemes_to_class,
            "class_to_lexemes": class_to_lexemes,
        }

    @classmethod
    def from_serializable(cls, payload: Dict) -> "Morphology":
        """Reconstruct a Morphology from a snapshot produced by to_serializable."""
        stems = list(payload["stems"])
        affixes = list(payload["affixes"])
        slot_probs = list(payload["slot_probabilities"])
        forms = list(payload["forms"])
        rule_names = list(payload.get("cascade_rules", []) or [])
        origin_dialect_idx = int(payload.get("origin_dialect_idx", 0))
        seed = int(payload.get("seed", 0))
        boundary = payload.get("boundary", MORPH_BOUNDARY)
        lexemes_to_class = list(payload.get("lexemes_to_class", []) or [])
        class_to_lexemes = list(payload.get("class_to_lexemes", []) or [])

        if rule_names:
            rules = [phonrules.RULES[name] for name in rule_names]
            cascade = phonrules.Cascade(*rules)
        else:
            cascade = phonrules.Cascade(*[])

        obj = cls.__new__(cls)
        obj.boundary = boundary
        obj.affix_list = list(affixes)
        obj.stem_list = list(stems)
        obj.cascade = cascade
        obj.origin_dialect_idx = int(origin_dialect_idx)
        tot_freq = sum(slot_probs)
        obj.slot_probabilities = [f / tot_freq for f in slot_probs]
        obj.stem_probabilities = zipf(len(stems))
        obj.stem_to_probabilities = {
            s: p for s, p in zip(obj.stem_list, obj.stem_probabilities)
        }
        obj.freeze_phonology = False
        obj.transfers = [0] * len(obj.stem_list)
        obj.stem_changes = [False] * len(obj.stem_list)

        obj.word_forms = {}
        for stem, stem_prob, stem_forms in zip(
            obj.stem_list, obj.stem_probabilities, forms
        ):
            wf = WordForms.from_data(
                stem=stem,
                affixes=obj.affix_list,
                forms=stem_forms,
                stem_prob=float(stem_prob),
                affix_probs=obj.slot_probabilities,
                cascade=obj.cascade,
                boundary=obj.boundary,
            )
            obj.word_forms[stem] = wf

        obj._compute_signatures_and_paradigms()
        obj.patterns = defaultdict(list)
        obj.pattern_probability_mass = defaultdict(float)
        obj.seed = seed
        obj.lexemes_to_class = defaultdict(lambda: -1)
        for k, v in lexemes_to_class:
            obj.lexemes_to_class[k] = v
        obj.class_to_lexemes = defaultdict(list)
        for k, v in class_to_lexemes:
            obj.class_to_lexemes[k] = v
        obj._initialize_rng()
        return obj

    def compute_below_threshold_signatures(self, prob) -> Sequence[Tuple[int]]:
        signatures = []
        for stem in self.stem_list:
            sig = self.stem_alternation_signature(stem)
            signatures.append(self.prob_threshold_signature(stem, prob))
        return signatures

    def dump_lexicon(self) -> Sequence[Sequence[str]]:
        entries = []
        for stem in self.word_forms:
            word_forms = self.word_forms[stem]
            forms = word_forms.forms
            paradigm_pattern_string = word_forms.paradigm_pattern_string
            stem_alternation_signature_string = (
                word_forms.stem_alternation_signature_string
            )
            entries.append(
                [
                    stem_alternation_signature_string,
                    paradigm_pattern_string,
                    stem,
                ]
                + forms
            )
        return entries

    def write_lexicon(self, path: str) -> None:
        with open(path, "w") as stream:
            for t, s, entry in zip(
                self.transfers,
                self.stem_changes,
                self.dump_lexicon(),
            ):
                sig = entry[0]
                par = entry[1]
                try:
                    pname = self.paradigm_names[par]
                except KeyError:
                    pname = "UNK"  # shouldn't happen: need to trace why it's happening
                stem = entry[2]
                forms = " ".join(entry[3:])
                dialect_idx = int(getattr(self, "origin_dialect_idx", 0))
                component_id = int(getattr(self, "component", 0))
                stream.write(
                    f"{t}\t{s}\t{sig}\t{pname}\t{par}\t{stem}"
                    f"\t{forms}\t{dialect_idx}\t{component_id}\n"
                )

    def compute_morphology_statistics(self) -> Dict[str, float]:
        """Computes the purely morphological component of the system rewards.

        - Number of paradigms.
        - Number of stem alternate patterns.
        - Phonetic distance between forms.
        - Articulatory ease.

        Returns:
          A dictionary with the statistics.
        """
        statistics = {}
        statistics["paradigms"] = len(self.paradigm_names)
        statistics["stem_alternate_patterns"] = len(self.patterns)

        def deaccent(s):
            return s.replace("'", "").replace('"', "")

        # Proxy for phonetic diversity is the number of states in the optimized
        # acceptor constructed with all the forms. The more states, the less sharing
        # in the beginnings of words so the more diversity.

        accep = py.union(*[deaccent(f) for f in self.all_forms()]).optimize()
        statistics["phonetic_non_confusability"] = accep.num_states()

        # Entropy of the stem-alternation signature distribution across lexemes
        total_lexemes = sum(self.signature_counts.values())
        if total_lexemes > 0:
            probs = [c / total_lexemes for c in self.signature_counts.values()]
            statistics["stem_alternation_entropy"] = -sum(
                [p * math.log(p, 2) for p in probs if p > 0]
            )
        else:
            statistics["stem_alternation_entropy"] = 0.0

        # Complexity: average number of unique indices in each lexeme's signature
        if self.signatures:
            complexities = [len(set(sig)) for sig in self.signatures]
            statistics["complexity"] = sum(complexities) / len(complexities)
        else:
            statistics["complexity"] = 0.0

        # Total number of transfers recorded for this morphology
        statistics["transfers"] = sum(self.transfers)

        return statistics

    def compute_signature_statistics(self) -> Dict[str, float]:
        """For each distinct signature compute the proportion of the lexicon it comprises."""
        signature_stats = defaultdict(int)
        for signature in self.signatures:
            signature_stats[signature] += 1
        return signature_stats
