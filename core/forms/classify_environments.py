import matplotlib.pyplot as plt
import pynini as py

from core.forms.form_classifier import classify_form, MATCHERS
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from typing import Callable, Dict, Optional, Sequence


class EnvironmentClassifier:
  def __init__(
      self,
      environments: Sequence[str],
      targets: Sequence[str],
      criterion: str = "log_loss",
      max_depth: Optional[int] = None,
      sample_weights: Optional[Sequence[float]] = None,
      matchers: Dict[str, py.FstLike] = MATCHERS,
      classifier: Callable[str, Dict[str, bool]] = classify_form,
  ):
    assert len(environments) == len(targets)
    self.environments = environments
    self.X_labels = list(matchers.keys())
    self.X = [
      [int(t) for t in classifier(e).values()] for e in self.environments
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
    self.classifier = classifier

  def _train(self):
    self.tree.fit(self.X, self.Y, sample_weight=self.sample_weights)

  def plot(self, show=True, title: str=None, path: str=None) -> None:
    fig, ax = plt.subplots(figsize=(15, 7.5))
    plot_tree(
      self.tree,
      ax=ax,
      feature_names=self.X_labels,
      class_names=self.Y_labels,
      fontsize=10,
    )
    if title:
      plt.title(title)
    if show:
      plt.show()
    if path:
      plt.savefig(path)
    plt.close()

  def get_rules(self):
    return export_text(
      self.tree,
      feature_names=self.X_labels,
      class_names=self.Y_labels,
    )

  def predict(self, e: str):
    X = [[int(t) for t in self.classifier(e).values()]]
    [Y] = self.tree.predict(X)
    return self.Y_labels[Y]
