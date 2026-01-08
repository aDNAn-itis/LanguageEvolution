"""Phonological rules.

TODO(rws): We should merge this with what we are doing for ConLang.
"""

from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import core.forms.classify_environments as ce
import core.phonology.phonemes as ph
import pynini as py

from enum import Enum
from pynini.lib import byte
from pynini.lib import rewrite

BOUNDARIES = [ph.GAP_MARKER, ph.MORPH_BOUNDARY, ph.WORD_BOUNDARY]


def _morph_boundary_conservation(inp: str, out: str) -> bool:
    """For simplicity in processing rules MUST preserve boundaries.

    Furthermore the ordering must be preserved.
    """
    inbound = "".join([c for c in inp if c in BOUNDARIES])
    outbound = "".join([c for c in out if c in BOUNDARIES])
    if inbound != outbound:
        msg = (
            f"Input boundary sequence `{inbound}` does not "
            f"match output boundary sequence `{outbound}`"
        )
        raise Exception(msg)


RULES = {}


class RuleSchema:
    """RuleSchema.

    Derived classes must implement _apply and _list_maker.
    """

    def __init__(self):
        self.name = ""
        pass

    def _apply(self, string: str) -> Any:
        raise NotImplementedError

    def _list_maker(self, output: Any) -> Sequence[str]:
        raise NotImplementedError

    def tolist(self, inp: str) -> Sequence[str]:
        output = self._list_maker(self._apply(inp))
        for out in output:
            _morph_boundary_conservation(inp, out)
        return output

    # Returns the first string.
    def tostring(self, string) -> str:
        return self.tolist(string)[0]


class Rule(RuleSchema):
    """Container for phonological rules."""

    def __init__(
        self,
        tau: py.FstLike,
        lamda: py.FstLike,
        rho: py.FstLike,
        sigma_star: Optional[py.FstLike] = None,
        name: str = "",
        direction: str = "ltr",
    ) -> None:
        if not sigma_star:
            sigma_star = py.closure(byte.BYTE)
        self._rule = py.cdrewrite(
            tau,
            lamda,
            rho,
            sigma_star,
            direction=direction,
        )
        self.name = name
        if self.name != "":
            RULES[self.name] = self
        self.tau = tau
        self._change = None

    def __repr__(self):
        return f"<RULE '{self.name}'>"

    @property
    def rule(self) -> py.FstLike:
        return self._rule

    # NB: This will raise an error if tau is cyclic.
    def change(self) -> Sequence[Tuple[str]]:
        if self._change is None:
            self._change = []
            for i in self.tau.paths().istrings():
                output = (i @ self.tau).optimize()
                for o in output.paths().ostrings():
                    self._change.append((i, o))
            self._change.sort()
        return self._change

    def _apply(self, string: str) -> py.FstLike:
        return string @ self._rule

    def _list_maker(self, output: py.FstLike) -> Sequence[str]:
        return list(output.paths().ostrings())


def _replace_prefix(
        env: str,
        tar: str,
        i: str,
        changes: Sequence[str],
        seq: Sequence[str],
        assembler: Callable[str, str],
) -> None:
    if tar.startswith(i):
        for o in changes:
            seq.append(assembler(env, f"{o}{tar[len(i):]}"))


def _replace_suffix(
        env: str,
        tar: str,
        i: str,
        changes: Sequence[str],
        seq: Sequence[str],
        assembler: Callable[str, str],
) -> None:
    if tar.endswith(i):
        for o in changes:
            seq.append(assembler(env, f"{tar[:-len(i)]}{o}"))


class _Change(Enum):
  SKIP = 1
  CHANGE = 2
  NOCHANGE = 3


# TODO(rws): While the decision tree classifier can of course handle multiple
# output classes, right now this bakes in a two-way classification.
class TreeRule(RuleSchema):
    """Rule schema based on decision trees."""
    def __init__(
            self,
            classifier: ce.EnvironmentClassifier,
            changes: Dict[str, Sequence[str]],
            trigger: Sequence[str],
            splitter: Callable = lambda x: x.split("#"),
            assembler: Callable = lambda x, y: f"{x}#{y}",
            replacer: Callable = _replace_prefix,
            name: str = "",
            fix_braces: bool = True,
    ):
        self.classifier = classifier
        self.changes = changes
        self.trigger = trigger
        self.splitter = splitter
        self.assembler = assembler
        self.replacer = replacer
        self.name = name
        self.fix_braces = fix_braces

    def change(self):
        result = []
        for i in self.changes:
            for o in  self.changes[i]:
                result.append((i, o))
        return result

    def _apply(self, string: str) -> Sequence[str]:
        if self.classifier is None:
            return py.accep(string)
        env, tar = self.splitter(string)
        clas = self.classifier.predict(env)
        seq = []
        if clas in self.trigger:
            for i in self.changes:
                self.replacer(
                    env,
                    tar,
                    i,
                    self.changes[i],
                    seq,
                    self.assembler,
                )
        if not seq:
            seq.append(self.assembler(env, tar))
        seq = py.union(*seq)
        return seq

    def _list_maker(self, output: Any) -> Sequence[str]:
        return list(output.paths().ostrings())

    class Change(Enum):
        SKIP = 1
        CHANGE = 2
        NOCHANGE = 3

    @staticmethod
    def create_training_and_classifier(
            inputs: Sequence[str],
            outputs: Sequence[str],
            environments: Sequence[str],
            change: str,
            nochange: str,
            name: str,
            accessor: Callable[[str, str], Tuple[str, str, bool]],
            matchers: Dict[str, Any],
            classifier: Callable[str, Dict[str, bool]],
            splitter: Callable = lambda x: x.split("#"),
            assembler: Callable = lambda x, y: f"{x}#{y}",
            replacer: Callable = _replace_prefix,
            sample_weights: Optional[Sequence[float]] = None,
    ) -> Tuple[
        Sequence[Tuple[str]],
        Sequence[int],
        ce.EnvironmentClassifier,
        "TreeRule",
    ]:
        """Construct training data and classifier

        Inputs: sequence of strings.
        Outputs: sequence of possibly changed strings.
        Environments: environments in which the strings find themselves.

        """
        assert len(inputs) == len(outputs) == len(environments)
        # TODO(rws): sample_weights are coming in as longer by a few weights
        # than the inputs and outputs. Since these are ad-hoc anyway (generated
        # from a Zipfian distribution typically) we can safely cut them but we
        # need to investigate why this is happening since the weights should be
        # generated with the length of the provided stem list.
        if sample_weights is not None:
            sample_weights = sample_weights[:len(inputs)]
        training = []
        pared_environments = []
        changes = defaultdict(set)

        def change_detector(i, o, changes):
            ci, co, is_mutation = accessor(i, o)
            if not is_mutation:
                return TreeRule.Change.NOCHANGE
            if ci not in changes:
                return TreeRule.Change.SKIP
            if co in changes[ci]:
                return TreeRule.Change.CHANGE
            return TreeRule.Change.NOCHANGE

        for i, o in zip(inputs, outputs):
            ci, co, is_mutation = accessor(i, o)
            if is_mutation and ci != co:
                changes[ci].add(co)
        changed_indices = []
        for idx, (i, o, e) in enumerate(zip(inputs, outputs, environments)):
            changed = change_detector(i, o, changes)
            if changed == TreeRule.Change.SKIP:
                continue
            changed = change if changed == TreeRule.Change.CHANGE else nochange
            training.append((i, o, changed))
            pared_environments.append(e)
            if changed == change:
                changed_indices.append(idx)
        targets = [t[2] for t in training]
        if not training:
            classifier = None
        else:
            classifier = ce.EnvironmentClassifier(
                environments=pared_environments,
                targets=targets,
                matchers=matchers,
                classifier=classifier,
                sample_weights=sample_weights,
            )
        rule = TreeRule(
            classifier=classifier,
            changes=changes,
            trigger=[change],
            name=name,
            splitter=splitter,
            assembler=assembler,
            replacer=replacer,
        )
        return training, changed_indices, classifier, rule


class Cascade(RuleSchema):
    """Cascade of rules."""

    def __init__(
        self,
        *rules: Sequence[RuleSchema],
    ) -> None:
        self._rules = rules
        self.num_rules = len(self._rules)
        self.rule_names = [r.name for r in self._rules]

    def __repr__(self):
        return f"<Cascade: {', '.join(self.rule_names)}>"

    def _apply(self, string: str) -> Any:
        output = string
        for r in self._rules:
            output = r._apply(output)
        return output

    def _list_maker(self, output: Any) -> Sequence[str]:
        return self._rules[-1]._list_maker(output)
