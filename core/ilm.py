from __future__ import annotations

from copy import deepcopy
from typing import Optional, Dict, Any

from core.agent import Agent


class LearnerFunction:
    """Base learner: copy parent's morphology into the child.

    Default behavior is intentionally simple and robust: deep-copy the
    parent's morphology so learners start with a complete grammar.
    """

    def __call__(self, parent: Agent, child: Agent) -> None:
        child.morphology = deepcopy(parent.morphology)

_POLICY_REGISTRY: dict[str, type[LearnerFunction]] = {
    "base": LearnerFunction,
}

def make_learner(cfg: dict) -> LearnerFunction:
    """Factory for learner functions.

    Parameters
    ----------
    cfg : dict
        Optional configuration. Recognized key: ``method`` (str). Current
        implementation supports only the default behavior and ignores other
        values, returning the base ``LearnerFunction``.
    """
    cfg = deepcopy(cfg)
    method = cfg.pop("method", None)
    if not method:
        cls = _POLICY_REGISTRY["base"]
    else:
        cls = _POLICY_REGISTRY[method]
    return cls(**cfg)

