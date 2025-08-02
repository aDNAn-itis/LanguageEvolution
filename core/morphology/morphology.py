"""New implementation of morphology, removing cruft.

Tools for assigning morphological patterns to paradigms and stem alternants.
"""

import core.phonology.phonrules as phonrules

import numpy as np
from collections import defaultdict
from typing import Sequence, Tuple, Union
import logging

from core.utils import stem_and_suffix, make_form
from core.morphology.wordforms import WordForms

class Morphology:
  """Container for morphology.

  Args:
    stem_list: A sequence of stems.
    affix_list: A sequence of affixes.
    cascade: A phonrules.Cascade of phonological rewrite rules.
    slot_frequences: Frequencies associated with each affix slot.
  """
  def __init__(
      self,
      stem_list: Sequence[str],
      affix_list: Sequence[str],
      slot_frequencies: Sequence[float],
      cascade: phonrules.Cascade,
  ) -> None:
    self.affix_list = affix_list
    self.stem_list = stem_list
    self.cascade = cascade
    tot_freq = sum(slot_frequencies)
    self.slot_probabilities = [f/tot_freq for f in slot_frequencies]
    self.stem_probabilities = utils.zipf(len(stem_list))
    self.stem_to_probabilities = {
      s: p for s, p in zip(self.stem_list, self.stem_probabilities)
    }
    self.freeze_phonology = False
    self.transfers = [0] * len(self.stem_list)
    self.stem_changes = [False] * len(self.stem_list)
    self._gen_forms()
    self._compute_signatures_and_paradigms()

  def _gen_forms(self):
    self.word_forms = {
      stem : WordForms(
        stem=stem,
        stem_prob=stem_prob,
        affixes=self.affix_list,
        affix_probs=self.slot_probabilities,
        cascade=self.cascade,
      ) for stem, stem_prob in zip(self.stem_list, self.stem_probabilities)
    }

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
      p : f"Paradigm {i}" for i, p in enumerate(self.paradigm_probs.keys())
    }

  def set_stem_list(self, new_stem_list: Sequence[str], gen_forms: bool=False):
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
      gen_forms: bool=False,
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

  def set_cascade(self, cascade: phonrules.Cascade):
    """Sets a new rule cascade.

    Args:
       cascade: a phonrules.Cascade of phonological rewrite rules.
    """
    self.cascade = cascade
    self._gen_forms()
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
      freeze_phonology: bool=True,
      record_transfer: bool=False,
      stem_change: bool=False,
  ) -> None:
    """Sets the form at stem_index / affix_index.

    Args:
      stem_index: stem index
      affix_index: affix index
      form: new form
      freeze_phonology: set the freeze_phonology bit
      record_transfer: record the transfer in self.transfers
      stem_change: this transfer involves a stem change
    """
    if freeze_phonology:
      self.freeze_phonology = True
    assert stem_index < len(self.stem_list)
    assert affix_index < len(self.affix_list)
    stem = self.stem_list[stem_index]
    self.word_forms[stem].set_form(affix_index, form, reset_signature=True)
    self._compute_signatures_and_paradigms()
    if record_transfer:
      self.transfers[stem_index] += 1
      # Don't nix a True for this.
      if not self.stem_changes[stem_index]:
        self.stem_changes[stem_index] = stem_change

  def set_signature(
      self,
      stem_index: int,
      new_signature: Tuple[int],
      compute_signatures: bool=True,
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
    stems_and_suffixes = [stem_and_suffix(s) for s in word_form.forms]
    idx_to_str = {
      i: b for i, b in zip(old_signature, [s[0] for s in stems_and_suffixes])
    }
    new_stems = [idx_to_str[min(idx, old_sig_max)] for idx in new_signature]
    new_forms = [
      make_form(b, a) for b, a in zip(
        new_stems,
        [s[1] for s in stems_and_suffixes],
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
      self.set_signature(stem_index, new_signature, compute_signatures=False)
    self._compute_signatures_and_paradigms()

  def all_forms(self) -> Sequence[Sequence[str]]:
    forms = []
    for entries in self.dump_lexicon():
      forms.extend(entries[3:])
    return forms

  def random_generation(self, n: int=100) -> Sequence[Tuple[int, int, str]]:
    """Randomly generate from the morphology.

    Args:
      n: Number of forms to generate
    Returns:
      A sequence of tuples of the form (stem_index, affix_index, form)
    """
    result = []
    stem_indices = np.random.choice(
      range(len(self.stem_list)),
      n,
      p=self.stem_probabilities,
    )
    affix_indices = np.random.choice(
      range(len(self.affix_list)),
      n,
      p=self.slot_probabilities,
    )
    result = []
    return [
      (si, ai, self.word_forms[self.stem_list[si]].forms[ai])
      for si, ai in zip(stem_indices, affix_indices)
    ]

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
        ] +
        forms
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
        stream.write(f"{t}\t{s}\t{sig}\t{pname}\t{par}\t{stem}\t{forms}\n")
