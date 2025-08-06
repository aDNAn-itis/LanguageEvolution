from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Sequence, Tuple

import logging
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# Should change morphology dir name -> forms
import core.forms.morphology as morph
from copy import deepcopy


class ExtensionPolicy(ABC):
    """Anything that can be called on a Morphology to mutate it in place."""

    @abstractmethod
    def __call__(
        self, 
        m: morph.Morphology,
    ) -> bool:
        pass


class DrasticSimplify(ExtensionPolicy):
    def __init__(self, *, thresh: float = 0.9):
        self.thresh = thresh

    def __call__(self, m: morph.Morphology) -> bool:
        return self._simplify(m, self.thresh)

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
    

class TreeFill(ExtensionPolicy):
    def __init__(self, *, prob: float = 1e-4, criterion: str = "log_loss"):
        self.prob = prob
        self.criterion = criterion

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

    def _fill(self, m: morph.Morphology, prob: float, criterion: str) -> bool:
        truncated = [
            m.prob_threshold_signature(stem, prob) for stem in m.stem_list
        ]
        filler = self._Filler(truncated, criterion)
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

    def __call__(self, m: morph.Morphology) -> bool:
        return self._fill(m, self.prob, self.criterion)


class SwitchAfterK(ExtensionPolicy):
    def __init__(
        self,
        *,
        k: int,
        thresh: float = 0.6,
        prob: float = 1e-4,
        criterion: str = "log_loss",
    ):
        self.k = k
        self.step = 0
        self.fill_phase = TreeFill(prob=prob, criterion=criterion)
        self.simplify_phase = DrasticSimplify(thresh=thresh)

    def __call__(self, m: morph.Morphology) -> bool:
        policy = self.simplify_phase if self.step >= self.k else self.fill_phase
        changed = policy(m)
        self.step += 1
        return changed

_POLICY_REGISTRY: dict[str, type[ExtensionPolicy]] = {
    "drastic"   : DrasticSimplify,
    "tree"      : TreeFill,
    "switch_k"  : SwitchAfterK,
}

def make_policy(cfg: dict) -> ExtensionPolicy:
    """
    cfg example
        {"method": "drastic"}
        {"method": "switch_k", "k": 10}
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
    return cls(**cfg)