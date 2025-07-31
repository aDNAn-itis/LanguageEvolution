"""Signature-completion (extension) utilities.

The preliminary implementation lived in `preliminary/signature_slot_predictor.py`
and provided a very small wrapper around scikit-learn decision-tree
classifiers that could "fill in" unknown (-1) cells of a stem-alternation
signature.  That functionality is still handy, so we port it here.

Usage
-----
>>> from core.extension import Classifier
>>> tree = Classifier(training_signatures, use_num_slots=True)
>>> completed = tree.fill(partial_signature)

This module now also houses *all* strategies that can update / extend a
Morphology instance once learning evidence becomes available.  Two
algorithms are currently implemented:

1. drastic_reset_signatures – collapse signatures when one variant
dominates;
2. tree_based_prediction      – fill low-frequency slots with a decision-
                                  tree ensemble.

Each strategy is exposed through the STRATEGIES registry so that the
simulation code (or YAML config files) can pick the desired method by
name.
"""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from typing import Sequence, Tuple

import numpy as np
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------
# Public exports
# ---------------------------------------------------------------------
__all__ = [
    "Classifier",
    "drastic_reset_signatures",
    "tree_based_prediction",
    "STRATEGIES",
]

# ---------------------------------------------------------------------
# Core helper – slot-filling classifier
# ---------------------------------------------------------------------

class Classifier:
    """Decision-tree ensemble for slot prediction in morphological signatures."""

    def __init__(
        self,
        training_signatures: Sequence[Tuple[int]],
        *,
        use_num_slots: bool = False,
        criterion: str = "gini",
    ) -> None:
        lengths = list({len(s) for s in training_signatures})
        assert len(lengths) == 1, "All signatures must have the same length"
        self.length = lengths[0]
        self.training_signatures = training_signatures
        self.use_num_slots = use_num_slots
        self.criterion = criterion

        # Build per-slot training matrices.
        self.X: list[list[list[float]]] = []
        self.Y: list[list[int]] = []
        for i in range(self.length):
            X_slot: list[list[float]] = []
            Y_slot: list[int] = []
            for sig in training_signatures:
                if sig[i] == -1:
                    continue  # Unknown at this slot → cannot use as training row
                prefix_features: list[float] = []
                if use_num_slots:
                    max_sig = max(sig)
                    prefix_features.append(0 if max_sig == -1 else max_sig)
                # Replace -1 with NaN so the tree can treat it as missing.
                prefix_features.extend([
                    x if x > -1 else np.nan for x in sig[:i] + sig[i + 1 :]
                ])
                X_slot.append(prefix_features)
                Y_slot.append(sig[i])
            self.X.append(X_slot)
            self.Y.append(Y_slot)

        # One decision tree per signature position.
        self.trees = [
            DecisionTreeClassifier(criterion=self.criterion) for _ in range(self.length)
        ]
        self.train()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Fit each per-slot decision tree."""
        for X, Y, tree in zip(self.X, self.Y, self.trees):
            if X:  # Only train if we have rows for this slot.
                tree.fit(X, Y)

    def fill(self, sig: Tuple[int], *, sequential: bool = False) -> Tuple[int]:
        """Fill in unknown (-1) values of *sig* and return a new signature."""
        assert len(sig) == self.length, "Signature length mismatch"
        if -1 not in sig:
            return sig  # already complete

        new_sig = list(sig)
        for i, val in enumerate(sig):
            if val != -1:
                continue
            # Build feature vector for this position.
            features: list[float] = []
            if self.use_num_slots:
                max_sig = max(new_sig if sequential else sig)
                features.append(0 if max_sig == -1 else max_sig)
            prefix_seq = list(new_sig[:i]) if sequential else list(sig[:i])
            suffix_seq = list(sig[i + 1 :])
            features.extend([x if x > -1 else np.nan for x in prefix_seq + suffix_seq])
            # Predict and fill.
            predicted = int(self.trees[i].predict([features])[0])
            new_sig[i] = predicted
        return tuple(new_sig)

    # Diagnostic helper – identical to the original naming.
    def plot(self, idx: int):  # pragma: no cover – diagnostic only
        import matplotlib.pyplot as plt
        from sklearn.tree import plot_tree

        assert 0 <= idx < self.length
        plot_tree(self.trees[idx])
        plt.show()


# ---------------------------------------------------------------------
# Extension strategies – paradigm modification algorithms
# ---------------------------------------------------------------------

def drastic_reset_signatures(morphology, thresh: float = 0.9) -> None:
    """Collapse signatures when one variant overwhelmingly dominates.

    For each *set* of slots, if the most frequent full signature accounts for
    at least *thresh* share of that set, every rarer signature is replaced by
    the dominant one (akin to the `--explore_updates=drastic` behaviour in the
    preliminary code).
    """

    stats = defaultdict(lambda: defaultdict(int))
    sigs = []
    for stem in morphology.stem_list:
        sig = morphology.stem_alternation_signature(stem)
        stats[str(set(sig))][sig] += 1
        sigs.append(sig)

    # Decide winner per slot set.
    replacements = {}
    for key in stats:
        if max(stats[key].values()) / sum(stats[key].values()) >= thresh:
            best = max(stats[key].items(), key=lambda it: it[1])[0]
            replacements[key] = best

    # Apply.
    indices: list[int] = []
    new_signatures: list[Tuple[int]] = []
    for i, sig in enumerate(sigs):
        try:
            best = replacements[str(set(sig))]
        except KeyError:
            continue
        if best != sig:
            indices.append(i)
            new_signatures.append(best)
    morphology.set_signatures(indices, new_signatures)


def tree_based_prediction(
    morphology,
    prob: float,
    path: str | None = None,
) -> None:
    """Fill low-probability slots with decision-tree predictions."""

    signatures = morphology.compute_below_threshold_signatures(prob)
    if not signatures:
        return

    tree = Classifier(
        training_signatures=signatures,
        use_num_slots=True,
        criterion="log_loss",
    )

    indices: list[int] = []
    new_signatures: list[Tuple[int]] = []
    for i, signature in enumerate(signatures):
        new_signature = tree.fill(signature, sequential=True)
        if new_signature != signature:
            indices.append(i)
            new_signatures.append(new_signature)

    if path:
        with open(path, "w") as f:
            sigs = [
                morphology.stem_alternation_signature(morphology.stem_list[i])
                for i in indices
            ]
            trunc_sigs = [signatures[i] for i in indices]
            for sig, trunc_sig, new_sig in zip(sigs, trunc_sigs, new_signatures):
                tag = 1 if new_sig == sig else 0
                f.write(f"{tag}\t{sig}\t{trunc_sig}\t{new_sig}\n")

    morphology.set_signatures(indices, new_signatures)


# ---------------------------------------------------------------------
# Simple public registry so callers can choose a strategy by name
# ---------------------------------------------------------------------

STRATEGIES = {
    "drastic": drastic_reset_signatures,
    "tree": tree_based_prediction,
}
