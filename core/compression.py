import importlib
import inspect
import os

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Union

from core.forms import morphology as morph
from core.forms.utils import stem_and_affix
from core.phonology.phonrules import TreeRule, _replace_prefix
from copy import deepcopy
from math import sqrt

import core.phonology.treerule as tr


class CompressionPolicy(ABC):
    """Anything that can be called on a Morphology to mutate it in place."""

    @abstractmethod
    def __call__(
        self,
        m: morph.Morphology,
        tick: Optional[int] = None,
    ) -> bool:
        pass


class DrasticSimplify(CompressionPolicy):
    def __init__(
            self,
            *,
            thresh: float = 0.9,
            weighted: bool = False,  # Weight signatures by stem probability.
            paradigm_thresh: float = 0.0,
            seed: Optional[int] = None,
            agent_idx: Optional[int] = None,
    ):
        self.thresh = thresh
        self.weighted = weighted
        self.paradigm_thresh = paradigm_thresh
        self.agent_idx = agent_idx

    def __call__(self, m: morph.Morphology, tick: Optional[int] = None) -> bool:
        return self._simplify(
            m,
            self.thresh,
            self.weighted,
            self.paradigm_thresh,
        )

    @staticmethod
    def _simplify(
            m: morph.Morphology,
            thresh: float,
            weighted: bool,
            paradigm_thresh: float,
    ) -> bool:
        stats = defaultdict(lambda: defaultdict(float))
        sigs = []
        for stem, prob in zip(m.stem_list, m.stem_probabilities):
            sig = m.stem_alternation_signature(stem)
            if weighted:
                stats[str(set(sig))][sig] += prob
            else:
                stats[str(set(sig))][sig] += 1
            sigs.append(sig)

        replacements = {}
        for s in stats:
            if max(stats[s].values()) / sum(stats[s].values()) >= thresh:
                best = sorted(stats[s].items(), key=lambda it: it[1], reverse=True)[0][
                    0
                ]
                replacements[s] = best
        indices = []
        signatures = []
        for i, sig in enumerate(sigs):
            key = str(set(sig))
            best = replacements.get(key, sig)
            if best != sig:
                indices.append(i)
                signatures.append(best)
        if paradigm_thresh > 0:
            m.merge_paradigms(thresh=paradigm_thresh)
        if indices:
            m.set_signatures(indices, signatures)
            return True
        return False


class SnapToShapeSimplify(CompressionPolicy):
    """
    Snap signatures toward nearby frequent shapes, with a mild simplicity bias.
    - Distance: normalized Hamming.
    - Winner selection uses reweighted counts:  w_tilde(y) = w(y) / sqrt(k(y)),
      where k(y) is the number of distinct values in signature y.
    - Update a stem iff the winner's local dominance among neighbors >= thresh.

    Parameters
    ----------
    r : float
        Max normalized Hamming distance to count as a "neighbor" (0..1).
        Example: r = 1/6 allows snapping if <=1 position differs for length-6 sigs.
    thresh : float
        Dominance threshold (0..1). Higher = fewer changes.
    weighted : bool
        If True, weight occurrences by m.stem_probabilities; else count stems.
    paradigm_thresh : float
        If > 0, merge paradigms using this threshold
    seed : Optional[int]
        Present for API symmetry; not used here.

    Effect
    ------
    Pulls tails into the nearest frequent mode (preferring smaller k on ties),
    but won’t cause a flood unless the winner is locally dominant.
    """

    def __init__(
        self,
        *,
        r: float = 0.2,
        thresh: float = 0.6,
        weighted: bool = False,
        paradigm_thresh: float = 0.0,
        seed: Optional[int] = None,
        agent_idx: Optional[int] = None,
    ):
        self.r = r
        self.thresh = thresh
        self.weighted = weighted
        self.paradigm_thresh = paradigm_thresh
        self.agent_idx = agent_idx

    def __call__(self, m: morph.Morphology, tick: Optional[int] = None) -> bool:
        return self._simplify(
            m,
            self.r,
            self.thresh,
            self.weighted,
            self.paradigm_thresh,
        )

    @staticmethod
    def _simplify(
            m: morph.Morphology,
            r: float,
            thresh: float,
            weighted: bool,
            paradigm_thresh: float,
    ) -> bool:
        # 1) Collect per-stem signatures and per-stem weights.
        stems = list(m.stem_list)
        probs = list(m.stem_probabilities) if weighted else [1.0] * len(stems)
        sigs = []
        for stem in stems:
            sig = m.stem_alternation_signature(stem)
            sigs.append(sig)

        if not sigs:
            return False

        L = len(sigs[0])

        # 2) Aggregate corpus weights per unique signature (using tuple keys for dicts).
        def as_key(sig):
            return tuple(sig)

        w = defaultdict(float)  # raw corpus weight w(y)
        exemplar = {}           # map key -> some original object to pass back to m.set_signatures
        for sig, p in zip(sigs, probs):
            key = as_key(sig)
            w[key] += p
            if key not in exemplar:
                exemplar[key] = sig

        # Precompute k(y) per unique signature
        k_of = {key: len(set(key)) for key in w.keys()}

        # Normalized Hamming distance
        def hamming_norm(a_key, b_key) -> float:
            return sum(ax != bx for ax, bx in zip(a_key, b_key)) / L

        # 3) For each stem, consider neighbor signatures within radius r.
        indices, new_sigs = [], []
        keys = list(w.keys())
        # Precompute reweighted scores for all signatures (used many times)
        score = {key: (w[key] / sqrt(max(1, k_of[key]))) for key in keys}

        for i, sig in enumerate(sigs):
            s_key = as_key(sig)

            # Find neighbors within r (including itself; it will never trigger a change when chosen)
            nbrs = [key for key in keys if hamming_norm(s_key, key) <= r]
            if not nbrs:
                continue

            # Winner by reweighted score; tie-break by smaller k, then lexicographic for determinism
            nbrs.sort(key=lambda key: (-score[key], k_of[key], key))
            y_key = nbrs[0]

            if y_key == s_key:
                continue  # already at winner

            # Local dominance among neighbors using reweighted scores
            denom = sum(score[key] for key in nbrs)
            if denom <= 0:
                continue
            D = score[y_key] / denom

            if D >= thresh:
                indices.append(i)
                new_sigs.append(exemplar[y_key])

        if paradigm_thresh > 0:
            m.merge_paradigms(thresh=paradigm_thresh)
        if indices:
            m.set_signatures(indices, new_sigs)
            return True
        return False


class DecisionTreeSimplify(CompressionPolicy):
    def __init__(
            self,
            *,
            change_name: str,
            name: str,
            pdfs: str,
            agent_idx: Optional[int] = None,
            accessor: Union[Callable[str, str], str],
            matchers: Union[Dict[str, Any], str],
            classifier: Union[Callable[str, Dict[str, bool]], str],
            splitter: Callable = lambda x: x.split("#"),
            assembler: Callable = lambda x, y: f"{x}#{y}",
            replacer: Callable = _replace_prefix,
            use_sample_weights: bool = False,
    ):
        self.change_name = change_name
        self.name = name
        self.pdfs = pdfs
        self.agent_idx = agent_idx
        # accessor, matchers, and classifier likely come in as strings via
        # YAML. If so then we need to convert them.
        def _st(s):
            return isinstance(s, str)

        def _comp(module):
            parts = module.split(".")
            try:
                module, component = ".".join(parts[:-1]), parts[-1]
                module = importlib.import_module(module)
                return getattr(module, component)
            # Try to see if it is an attribute of a component of the module.
            except ModuleNotFoundError:
                module, component, attr = (
                    ".".join(parts[:-2]), parts[-2], parts[-1]
                )
                module = importlib.import_module(module)
                component = getattr(module, component)
                return getattr(component, attr)
            # This will fail before it gets here:
            return None

        self.accessor = _comp(accessor) if _st(accessor) else accessor
        self.matchers = _comp(matchers) if _st(matchers) else matchers
        self.classifier = _comp(classifier) if _st(classifier) else classifier
        self.splitter = _comp(splitter) if _st(splitter) else splitter
        self.assembler = _comp(assembler) if _st(assembler) else assembler
        self.replacer = _comp(replacer) if _st(replacer) else replacer
        self.use_sample_weights = use_sample_weights

    def __call__(self, m: morph.Morphology, tick: Optional[int] = None) -> bool:
        return self._simplify(
            m=m,
            change_name=self.change_name,
            name=self.name,
            pdfs=self.pdfs,
            agent_idx=self.agent_idx,
            accessor=self.accessor,
            matchers=self.matchers,
            classifier=self.classifier,
            splitter=self.splitter,
            assembler=self.assembler,
            replacer=self.replacer,
            tick=tick,
            use_sample_weights=self.use_sample_weights,
        )

    @staticmethod
    def _simplify(
            m: morph.Morphology,
            change_name: str,
            name: str,
            pdfs: str,
            agent_idx: int,
            accessor: Callable[str, str],
            matchers: Dict[str, Any],
            classifier: Callable[str, Dict[str, bool]],
            splitter: Callable,
            assembler: Callable,
            replacer: Callable,
            tick: int,
            use_sample_weights: bool,
    ) -> bool:
        inputs = []
        outputs = []
        environments = []
        sample_weights = None
        if use_sample_weights:
            sample_weights = [m.stem_to_probabilities[s] for s in m.word_forms]
        for stem in m.word_forms:
            for a1, form in zip(m.affix_list, m.word_forms[stem].forms):
                env, a2 = stem_and_affix(form, boundary=m.boundary)
                inputs.append(a1)
                outputs.append(a2)
                environments.append(env)
        (
            training,
            changed_indices,
            classifier,
            rule,
        ) = TreeRule.create_training_and_classifier(
            inputs=inputs,
            outputs=outputs,
            environments=environments,
            change=f"+{change_name}",
            nochange=f"-{change_name}",
            name=name,
            accessor=accessor,
            matchers=matchers,
            classifier=classifier,
            splitter=splitter,
            assembler=assembler,
            replacer=replacer,
            sample_weights=sample_weights,
        )
        mutated = False
        changed_indices = set(changed_indices)
        idx = 0
        all_changes = []
        for stem in m.word_forms:
            for ai, form in enumerate(m.word_forms[stem].forms):
                # TODO(rws): We need to reimplement the underlying tree rule
                # infrastructure since the way things are set up now, this is a
                # one-way operation. Let's say the rule is to decide whether to
                # change a /t/ into a /d/ in some affix. Then the changed case
                # is /d/. But that means that once you classify something as a
                # /d/, it cannot be changed back even if in a subsequently
                # trained tree, the environment would no longer support it being
                # a /d/. That is because when we construct the tree rule, we
                # define what the change condition as the trigger for the
                # rule. Only when the underlying decision tree classifies the
                # output as that trigger do we change anything. If the input
                # already has that change in place, and the decision tree
                # classifies it as being the unchanged case, then nothing
                # happens.
                if idx not in changed_indices:
                    new_form = rule.tostring(form)
                    if new_form != form:
                        m.word_forms[stem].set_form(ai, new_form, reset_signature=True)
                        mutated = True
                        all_changes.append({"old_form": form, "new_form": new_form})
                idx += 1
        if pdfs is not None and classifier is not None:
            os.makedirs(pdfs, exist_ok=True)
            path = f"{pdfs}/{name}_tick_{tick:03d}_agent_{agent_idx:03d}.png"
            classifier.plot(title=name, path=path, show=False)
            if all_changes:
                change_file = (
                    f"{pdfs}/{name}_tick_{tick:03d}_agent_{agent_idx:03d}.txt"
                )
                with open(change_file, "w") as fp:
                    for elt in all_changes:
                        fp.write(f"{elt['old_form']} -> {elt['new_form']}\n")
        return mutated


class DecisionTreeSimplify2(CompressionPolicy):
    def __init__(
            self,
            *,
            change_name: str,
            name: str,
            pdfs: str,
            agent_idx: Optional[int] = None,
            data_manipulator: tr.DataManipulator,
            use_sample_weights: bool = False,
    ):
        self.change_name = change_name
        self.name = name
        self.pdfs = pdfs
        self.agent_idx = agent_idx
        # accessor, matchers, and classifier likely come in as strings via
        # YAML. If so then we need to convert them.
        def _st(s):
            return isinstance(s, str)

        def _comp(module):
            parts = module.split(".")
            try:
                module, component = ".".join(parts[:-1]), parts[-1]
                module = importlib.import_module(module)
                return getattr(module, component)
            # Try to see if it is an attribute of a component of the module.
            except ModuleNotFoundError:
                module, component, attr = (
                    ".".join(parts[:-2]), parts[-2], parts[-1]
                )
                module = importlib.import_module(module)
                component = getattr(module, component)
                return getattr(component, attr)
            # This will fail before it gets here:
            return None

        self.data_manipulator = (
            _comp(data_manipulator) if _st(data_manipulator) else data_manipulator
        )
        self.use_sample_weights = use_sample_weights

    def __call__(self, m: morph.Morphology, tick: Optional[int] = None) -> bool:
        return self._simplify(
            m=m,
            change_name=self.change_name,
            name=self.name,
            pdfs=self.pdfs,
            agent_idx=self.agent_idx,
            data_manipulator=self.data_manipulator,
            tick=tick,
            use_sample_weights=self.use_sample_weights,
        )

    @staticmethod
    def _simplify(
            m: morph.Morphology,
            change_name: str,
            name: str,
            pdfs: str,
            agent_idx: int,
            data_manipulator: tr.DataManipulator,
            tick: int,
            use_sample_weights: bool,
    ) -> bool:
        data = []
        sample_weights = None
        if use_sample_weights:
            sample_weights = [m.stem_to_probabilities[s] for s in m.word_forms]
        for stem in m.word_forms:
            for form in m.word_forms[stem].forms:
                data.append(form)
        (
            training,
            classifier,
            rule,
        ) = tr.TreeRule.create_training_and_classifier(
            data=data,
            data_manipulator=data_manipulator,
            sample_weights=sample_weights,
        )
        mutated = False
        all_changes = []
        for stem in m.word_forms:
            for ai, form in enumerate(m.word_forms[stem].forms):
                new_form = rule.tostring(form)
                if new_form != form:
                    m.word_forms[stem].set_form(ai, new_form, reset_signature=True)
                    mutated = True
                    all_changes.append({"old_form": form, "new_form": new_form})
        if pdfs is not None and classifier is not None:
            os.makedirs(pdfs, exist_ok=True)
            path = f"{pdfs}/{name}_tick_{tick:03d}_agent_{agent_idx:03d}.png"
            classifier.plot(title=name, path=path, show=False)
            if all_changes:
                change_file = (
                    f"{pdfs}/{name}_tick_{tick:03d}_agent_{agent_idx:03d}.txt"
                )
                with open(change_file, "w") as fp:
                    for elt in all_changes:
                        fp.write(f"{elt['old_form']} -> {elt['new_form']}\n")
        return mutated


class NullCompression(CompressionPolicy):
    """No-op compression policy.  Always returns False (no change)."""

    def __init__(self, **kwargs) -> None:
        pass

    def __call__(
        self,
        m: morph.Morphology,
        tick: Optional[int] = None,
    ) -> bool:
        return False


_POLICY_REGISTRY: dict[str, type[CompressionPolicy]] = {
    "drastic": DrasticSimplify,
    "snap_to_shape": SnapToShapeSimplify,
    "decision_tree": DecisionTreeSimplify,
    "decision_tree_2": DecisionTreeSimplify2,
    "none": NullCompression,
}


def make_policy(cfg: dict) -> CompressionPolicy:
    """
    cfg example
        {"method": "drastic"}
    """
    cfg = deepcopy(cfg)
    try:
        method = cfg.pop("method")
        cls = _POLICY_REGISTRY[method]
    except KeyError as e:
        raise ValueError(
            f"Unknown extension policy '{method}'. "
            f"Available: {list(_POLICY_REGISTRY)}"
        ) from e
    params = inspect.signature(cls).parameters.keys()
    cfg = {c: cfg[c] for c in cfg if c in params}
    return cls(**cfg)
