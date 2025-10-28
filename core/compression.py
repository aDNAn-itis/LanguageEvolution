from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Optional

from core.forms import morphology as morph
from copy import deepcopy


class CompressionPolicy(ABC):
    """Anything that can be called on a Morphology to mutate it in place."""

    @abstractmethod
    def __call__(
        self,
        m: morph.Morphology,
    ) -> bool:
        pass


class DrasticSimplify(CompressionPolicy):
    def __init__(
            self,
            *,
            thresh: float = 0.9,
            weighted: bool = False,  # Weight signatures by stem probability.
            seed: Optional[int] = None,
    ):
        self.thresh = thresh
        self.weighted = weighted

    def __call__(self, m: morph.Morphology) -> bool:
        return self._simplify(m, self.thresh, self.weighted)

    @staticmethod
    def _simplify(m: morph.Morphology, thresh: float, weighted: bool) -> bool:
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
        if indices:
            m.set_signatures(indices, signatures)
            return True
        return False


_POLICY_REGISTRY: dict[str, type[CompressionPolicy]] = {
    "drastic": DrasticSimplify,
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
    return cls(**cfg)
