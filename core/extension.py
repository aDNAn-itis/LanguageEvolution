from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Optional, Sequence, Tuple

import logging
import numpy as np
from sklearn.tree import DecisionTreeClassifier

import core.morphology.morphology as morph


# --------------------------------------------------------------------------- #
# Generic base class (mirrors AdoptionPolicy)
# --------------------------------------------------------------------------- #

class ExtensionPolicy(ABC):
    """Anything that can be called on a Morphology to mutate it in place."""

    @abstractmethod
    def __call__(self, m: morph.Morphology) -> bool: ...
    # returns True iff the morphology changed


# --------------------------------------------------------------------------- #
# Default concrete policy
# --------------------------------------------------------------------------- #

class AnalogyExtensionPolicy(ExtensionPolicy):
    """
    **One‐stop** extender that optionally simplifies signatures and then fills
    missing slots by analogy (decision-tree prediction).

    Parameters
    ----------
    simplification_thresh : float | None
        If provided, perform majority-vote simplification first.  E.g.
        `0.9` means “if ≥ 90 % of signatures of the same *shape* are identical,
        replace the minority variants with that majority”.
        Pass `None` to skip the step.
    analog_prob : float
        Probability threshold used when marking a cell as “missing”.
    criterion : str
        Criterion for `sklearn.tree.DecisionTreeClassifier`.
    """

    def __init__(
        self,
        *,
        simplification_thresh: Optional[float] = 0.9,
        analog_prob: float = 1e-4,
        criterion: str = "log_loss",
    ) -> None:
        self.simplification_thresh = simplification_thresh
        self.analog_prob = analog_prob
        self.criterion = criterion

    # --------------------------------------------------------------------- #
    # Public entry point
    # --------------------------------------------------------------------- #

    def __call__(self, m: morph.Morphology) -> bool:
        changed = False
        if self.simplification_thresh is not None:
            changed |= self._simplify(m, self.simplification_thresh)
        changed |= self._analogy(m, self.analog_prob, self.criterion)
        return changed

    # --------------------------------------------------------------------- #
    # Internals
    # --------------------------------------------------------------------- #

    # 1) simplification ---------------------------------------------------- #

    @staticmethod
    def _simplify(m: morph.Morphology, thresh: float) -> bool:
        stats: dict[str, dict[Tuple[int], int]] = defaultdict(lambda: defaultdict(int))
        for stem in m.stem_list:
            sig = m.stem_alternation_signature(stem)
            stats[str(set(sig))][sig] += 1

        replacements: dict[str, Tuple[int]] = {}
        for shape, counts in stats.items():
            total = sum(counts.values())
            best_sig, best_n = max(counts.items(), key=lambda kv: kv[1])
            if best_n / total >= thresh:
                replacements[shape] = best_sig

        indices, new_sigs = [], []
        for i, stem in enumerate(m.stem_list):
            sig = m.stem_alternation_signature(stem)
            new = replacements.get(str(set(sig)))
            if new and new != sig:
                indices.append(i)
                new_sigs.append(new)

        if indices:
            m.set_signatures(indices, new_sigs)
            logging.info(f"Simplified {len(indices)} signatures (thresh={thresh})")
            return True
        return False

    # 2) analogy fill ------------------------------------------------------ #

    class _Filler:
        """One decision tree per slot."""

        def __init__(self, sigs: Sequence[Tuple[int]], criterion: str):
            lengths = {len(s) for s in sigs}
            if len(lengths) != 1:
                raise ValueError("Signatures differ in length")
            self.L = lengths.pop()
            self.trees = [
                DecisionTreeClassifier(criterion=criterion) for _ in range(self.L)
            ]
            self._train(sigs)

        def _train(self, sigs: Sequence[Tuple[int]]):
            X_cols, y_cols = [[] for _ in range(self.L)], [[] for _ in range(self.L)]
            for sig in sigs:
                max_slot = max(sig)
                numslot = [0] if max_slot == -1 else [max_slot]
                for i in range(self.L):
                    if sig[i] == -1:
                        continue
                    feats = numslot + [
                        x if x > -1 else np.nan for x in sig[:i] + sig[i + 1 :]
                    ]
                    X_cols[i].append(feats)
                    y_cols[i].append(sig[i])
            for T, X, y in zip(self.trees, X_cols, y_cols):
                if len(y) > 0:  # Only need some training data
                    T.fit(X, y)

        def fill(self, sig: Tuple[int]) -> Tuple[int]:
            sig = list(sig)
            max_slot = max(sig)
            numslot = [0] if max_slot == -1 else [max_slot]
            for i, v in enumerate(sig):
                if v != -1:
                    continue
                feats = numslot + [
                    x if x > -1 else np.nan for x in sig[:i] + sig[i + 1 :]
                ]
                sig[i] = int(self.trees[i].predict([feats])[0])
            return tuple(sig)

    @staticmethod
    def _analogy(m: morph.Morphology, prob: float, criterion: str) -> bool:
        truncated = [
            m.prob_threshold_signature(stem, prob) for stem in m.stem_list
        ]
        filler = AnalogyExtensionPolicy._Filler(truncated, criterion)
        indices, new_sigs = [], []
        for i, sig in enumerate(truncated):
            filled = filler.fill(sig)
            if filled != sig:
                indices.append(i)
                new_sigs.append(filled)

        if indices:
            m.set_signatures(indices, new_sigs)
            logging.info(f"Analogy filled {len(indices)} signatures (prob≤{prob})")
            return True
        return False



# --------------------------------------------------------------------------- #
#  ••• 1) drastic-only policy (majority-vote simplification, NO tree) •••
# --------------------------------------------------------------------------- #

class DrasticOnlyPolicy(ExtensionPolicy):
    def __init__(self, *, thresh: float = 0.9):
        self.thresh = thresh

    def __call__(self, m: morph.Morphology) -> bool:
        return AnalogyExtensionPolicy._simplify(m, self.thresh)   # reuse helper


# --------------------------------------------------------------------------- #
#  ••• 2) tree-only policy (decision-tree fill, NO simplification) •••
# --------------------------------------------------------------------------- #

class TreeOnlyPolicy(ExtensionPolicy):
    def __init__(self, *, prob: float = 1e-4, criterion: str = "log_loss"):
        self.prob = prob
        self.criterion = criterion

    def __call__(self, m: morph.Morphology) -> bool:
        return AnalogyExtensionPolicy._analogy(m, self.prob, self.criterion)


# --------------------------------------------------------------------------- #
#  ••• 3) switch-after-k policy (tree for k steps, then drastic) •••
# --------------------------------------------------------------------------- #

class SwitchAfterK(ExtensionPolicy):
    def __init__(
        self,
        *,
        k: int,
        thresh: float = 0.9,
        prob: float = 1e-4,
        criterion: str = "log_loss",
    ):
        self.k = k
        self.step = 0
        self.tree_phase   = TreeOnlyPolicy(prob=prob, criterion=criterion)
        self.drastic_phase = DrasticOnlyPolicy(thresh=thresh)

    def __call__(self, m: morph.Morphology) -> bool:
        policy = self.drastic_phase if self.step >= self.k else self.tree_phase
        changed = policy(m)
        self.step += 1
        return changed


# --------------------------------------------------------------------------- #
#  UPDATE THE REGISTRY
# --------------------------------------------------------------------------- #

_POLICY_REGISTRY: dict[str, type[ExtensionPolicy]] = {
    "analogy"   : AnalogyExtensionPolicy,  # (drastic + tree)
    "drastic"   : DrasticOnlyPolicy,       # drastic only
    "tree"      : TreeOnlyPolicy,          # tree only
    "switch_k"  : SwitchAfterK,            # tree → drastic after k
}

def make_policy(name: str = "analogy", kind: str = None, **kwargs) -> ExtensionPolicy:
    # Support both 'name' and 'kind' for backward compatibility
    policy_name = kind if kind is not None else name
    try:
        cls = _POLICY_REGISTRY[policy_name]
    except KeyError as e:
        raise ValueError(
            f"Unknown extension policy '{policy_name}'. "
            f"Available: {list(_POLICY_REGISTRY)}"
        ) from e
    return cls(**kwargs)