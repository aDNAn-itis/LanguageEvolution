"""New implementation of tree rule
"""

from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import core.forms.classify_environments as ce
import core.phonology.phonemes as ph
import pynini as py

from core.phonology.phonrules import RuleSchema
from enum import Enum
from pynini.lib import byte
from pynini.lib import rewrite


class EnvironmentClassifier:
  def __init__(self, matchers: Dict[str, py.FstLike]):
    self.matchers = matchers

  def __call__(self, form):
    def _match(form, template):
      if (form @ template).num_states():
        return True
      return False
    return {m: _match(form, self.matchers[m]) for m in self.matchers}


OUT_OF_DOMAIN = "OUT_OF_DOMAIN"


class Replacer:
  def __init__(
      self,
      base_class: str,
      target_classifier: Callable[str, str],
      target_target: Callable[str, str],
      target_assembler: Callable[str, str],
      out_of_domain: str=OUT_OF_DOMAIN,
  ):
    self._base_class = base_class
    self._out_of_domain = out_of_domain
    self._forward = {}
    self._backward = {}
    self.target_classifier = target_classifier
    self._target_target = target_target
    self._target_assembler = target_assembler

  def add_mapping(self, set1, set2, class_):
    self._forward[class_] = {i: o for i, o in zip(set1, set2)}
    self._backward[class_] = {o: i for i, o in zip(set1, set2)}

  def __call__(self, tar, class2):
    class1 = self.target_classifier(tar)
    if class1 == class2:
      return tar
    if class1 == self._out_of_domain:
      return tar
    tartar = self._target_target(tar)
    if class1 == self._base_class:
      mapper = self._forward[class2]
    elif class2 in [self._base_class, self._out_of_domain]:
      mapper = self._backward[class1]
    else:
      mapper = self._backward[class1]
      tartar = mapper[tartar] if tartar in mapper else tartar
      mapper = self._forward[class2]
    output = mapper[tartar] if tartar in mapper else tartar
    return self._target_assembler(output, tar)


class DataManipulator:
  def __init__(
      self,
      environment_classifier: EnvironmentClassifier,
      splitter: Callable[str, Tuple[str, str]],
      assembler: Callable[Tuple[str, str], str],
      replacer: Replacer,
      out_of_domain: str = OUT_OF_DOMAIN,
  ):
    self.environment_classifier = environment_classifier
    self.splitter = splitter
    self.assembler = assembler
    self.replacer = replacer
    self.out_of_domain = out_of_domain
    self.target_classifier = replacer.target_classifier


class TreeRule(RuleSchema):
  def __init__(
      self,
      tree: ce.EnvironmentClassifier,
      data_manipulator: DataManipulator,
      name: str = "",
  ):
    self.tree = tree
    self.data_manipulator = data_manipulator
    self.name = name

  def _apply(self, string: str) -> Sequence[str]:
    if self.tree is None:
      return py.accep(string)
    context, target = self.data_manipulator.splitter(string)
    class_ = self.tree.predict(context)
    change = self.data_manipulator.replacer(target, class_)
    output = self.data_manipulator.assembler(context, change)
    return py.accep(output)

  def _list_maker(self, output: Any) -> Sequence[str]:
    return list(output.paths().ostrings())

  @staticmethod
  def create_training_and_classifier(
      data: Sequence[str],
      data_manipulator: DataManipulator,
      sample_weights: Optional[Sequence[float]] = None,
      name: Optional[str] = "",
  ):
    environments = []
    targets = []
    for d in data:
      context, target = data_manipulator.splitter(d)
      # TODO(rws): In general this may not be determinable solely on the basis
      # of the target, as in the case of Welsh soft mutation: without knowing
      # the other forms of a word, you don't know if a word beginning in /d/ is
      # the base form or the result of soft mutation of a word beginning with
      # /t/. So in such cases we must mark the output of a rule as belonging to
      # a given class so that, for example, /d_{len}/ is distinct from /d/.
      target = data_manipulator.target_classifier(target)
      if target == data_manipulator.out_of_domain:
        continue
      environments.append(context)
      targets.append(target)
    if not environments:
      tree = None
    else:
      tree = ce.EnvironmentClassifier(
        environments=environments,
        targets=targets,
        matchers=data_manipulator.environment_classifier.matchers,
        classifier=data_manipulator.environment_classifier,
        sample_weights=sample_weights,
      )
    rule = TreeRule(
      tree=tree,
      data_manipulator=data_manipulator,
      name=name,
    )
    return zip(environments, targets), tree, rule
