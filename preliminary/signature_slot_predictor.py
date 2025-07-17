import matplotlib.pyplot as plt
import numpy as np

from copy import copy
from sklearn.tree import DecisionTreeClassifier, plot_tree
from typing import Sequence, Tuple


class Classifier:

  def __init__(
      self,
      training_signatures: Sequence[Tuple[int]],
      use_num_slots: bool=False,
      criterion: str="gini",
  ):
    lengths = list(set(len(s) for s in training_signatures))
    assert len(lengths) == 1
    self.length = lengths[0]
    assert self.length > 0
    self.training_signatures = training_signatures
    self.X = []
    self.Y = []
    self.use_num_slots = use_num_slots
    self.criterion = criterion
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
          nslots + [x if x > -1 else np.nan for x in sig[:i] + sig[i + 1:]]
        )
        Y.append(sig[i])
      self.X.append(X)
      self.Y.append(Y)
    self.trees = [
      DecisionTreeClassifier(criterion=self.criterion)
      for _ in range(self.length)
    ]
    self.train()

  def train(self):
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
