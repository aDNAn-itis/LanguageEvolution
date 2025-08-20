from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Sequence, Tuple, Optional

import logging
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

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
    def __init__(self, *, thresh: float = 0.9, seed: Optional[int] = None):
        # seed accepted for API compatibility; not used by this strategy
        self.thresh = thresh

    def __call__(self, m: morph.Morphology) -> bool:
        return self._simplify(m, self.thresh)

    @staticmethod
    def _simplify(m: morph.Morphology, thresh: float) -> bool:
        stats = defaultdict(lambda: defaultdict(int))
        sigs = []
        for stem in m.stem_list:
            sig = m.stem_alternation_signature(stem)
            stats[str(set(sig))][sig] += 1
            sigs.append(sig)

        replacements = {}
        for s in stats:
            if max(stats[s].values()) / sum(stats[s].values()) >= thresh:
                best = sorted(stats[s].items(), key=lambda it: it[1], reverse=True)[0][0]
                replacements[s] = best
        indices = []
        signatures = []
        for i, sig in enumerate(sigs):
            try:
                best = replacements[str(set(sig))]
            except KeyError:
                continue
            if best != sig:
                indices.append(i)
                signatures.append(best)
        if indices:
            m.set_signatures(indices, signatures)
            logging.info(f"Simplified {len(indices)} signatures (thresh={thresh})")
            return True
        return False
    

class TreeFill(ExtensionPolicy):
    def __init__(self, *, prob: float = 1e-4, criterion: str = "log_loss", seed: Optional[int] = None):
        self.prob = prob
        self.criterion = criterion
        self.seed = seed

    class _Filler:
        """One decision tree per slot."""

        def __init__(
            self, 
            training_signatures: Sequence[Tuple[int]], 
            use_num_slots: bool=False,
            criterion: str="gini",
            random_state: Optional[int] = None,
            ):
            lengths = list(set(len(s) for s in training_signatures))
            if len(lengths) != 1:
                raise ValueError("Signatures differ in length")
            self.length = lengths[0]
            assert self.length > 0
            self.training_signatures = training_signatures
            self.X = []
            self.Y = []
            self.use_num_slots = use_num_slots
            self.criterio = criterion
            self.random_state = random_state
            for i in range(self.length):
                X = []
                Y = []
                for sig in self.training_signatures:
                    if sig[i] == -1:
                        continue
                    nslots = []
                    if self.use_num_slots:
                        max_sig = max(sig)
                        nslots = [0] if max_sig == -1 else [max_sig]
                    X.append(
                        nslots + [x if x > -1 else np.nan for x in sig[:i] + sig[i+1:]]
                    )
                    Y.append(sig[i])
                self.X.append(X)
                self.Y.append(Y)
            self.trees = [
                DecisionTreeClassifier(criterion=criterion, random_state=self.random_state)
                for _ in range(self.length)
            ]
            self._train()

        def _train(self):
            for X, Y, T in zip(self.X, self.Y, self.trees):
                T.fit(X, Y)

        def fill(self, sig: Tuple[int], sequential: bool=False) -> Tuple[int]:
            assert len(sig) == self.length
            if -1 not in sig:
                return sig
            new_sig = list(sig)
            nslots = []
            if self.use_num_slots:
                max_sig = max(sig)
                nslots = [0] if max_sig == -1 else [max_sig]
            for i, v in enumerate(sig):
                if sequential:
                    prefix = tuple(new_sig[:i])
                else:
                    prefix = sig[:i]
                if v == -1:
                    T = self.trees[i]
                    X = [x if x > -1 else np.nan for x in prefix + sig[i + 1:]]
                    [v] = T.predict([nslots + X])
                new_sig[i] = v
            return tuple(new_sig)
        
        def plot(self, idx: int) -> None:
            assert 0 <= idx < self.length
            plot_tree(self.trees[idx])
            plt.show()

    def _fill(self, m: morph.Morphology, prob: float, criterion: str) -> bool:
        signatures = m.compute_below_threshold_signatures(prob)
        if not signatures:
            return
        filler = self._Filler(
            signatures, 
            use_num_slots=True,
            criterion="log_loss",
            random_state=self.seed,
        )
        indices, new_signatures = [], []
        for i, signature in enumerate(signatures):
            new_signature = filler.fill(signature, sequential=True)
            if new_signature != signature:
                indices.append(i)
                new_signatures.append(new_signature)

        if indices:
            m.set_signatures(indices, new_signatures)
            logging.info(f"Slots filled {len(indices)} signatures (prob≤{prob})")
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
        seed: Optional[int] = None,
    ):
        self.k = k
        self.step = 0
        self.fill_phase = TreeFill(prob=prob, criterion=criterion, seed=seed)
        self.simplify_phase = DrasticSimplify(thresh=thresh, seed=seed)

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