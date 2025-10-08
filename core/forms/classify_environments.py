import matplotlib.pyplot as plt

from core.forms.form_classifier import classify_form, MATCHERS
from sklearn.tree import DecisionTreeClassifier, plot_tree
from typing import Optional, Sequence


class EnvironmentClassifier:
  def __init__(
      self,
      environments: Sequence[str],
      targets: Sequence[str],
      criterion: str = "log_loss",
      max_depth: Optional[int] = None,
      sample_weights: Optional[Sequence[float]] = None,
  ):
    assert len(environments) == len(targets)
    self.environments = environments
    self.X_labels = list(MATCHERS.keys())
    self.X = [
      [int(t) for t in classify_form(e).values()] for e in self.environments
    ]
    self.targets = targets
    self.target_labels = {t: i for i, t in enumerate(set(self.targets))}
    self.Y = [self.target_labels[t] for t in self.targets]
    self.Y_labels = [t for t in self.target_labels]
    self.criterion = criterion
    self.max_depth = max_depth
    self.tree = DecisionTreeClassifier(
      criterion=self.criterion,
      max_depth=max_depth,
    )
    self.sample_weights = sample_weights
    self._train()

  def _train(self):
    self.tree.fit(self.X, self.Y, sample_weight=self.sample_weights)

  def plot(self, show=True) -> None:
    plot_tree(
      self.tree,
      feature_names=self.X_labels,
      class_names=self.Y_labels,
    )
    if show:
      plt.show()

  def predict(self, e: str):
    X = [[int(t) for t in classify_form(e).values()]]
    [Y] = self.tree.predict(X)
    return self.Y_labels[Y]
