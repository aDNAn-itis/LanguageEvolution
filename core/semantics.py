from typing import Optional

import numpy as np


class SemanticSpace:
    """
    Minimal semantic space to attach optional meanings to lexemes and slots.

    - meaning(lexeme_index=..., slot_index=..., bias=None, ...): returns a unit
      vector for that (lexeme, slot) composition.
    - cosine(u, v): cosine similarity.
    - nearest_slot(vec): argmax over slot prototypes r_slot.
    - nearest_lexeme(vec): argmax over lexeme prototypes v_lexeme.
    """

    def __init__(self, v_lexeme: np.ndarray, r_slot: np.ndarray) -> None:
        self.v_lexeme = np.asarray(v_lexeme, dtype=np.float32)
        self.r_slot = np.asarray(r_slot, dtype=np.float32)

    @property
    def dim(self) -> int:
        return int(self.v_lexeme.shape[1])

    @staticmethod
    def random_init(
        num_lexemes: int, num_slots: int, dim: int = 8, seed: Optional[int] = None
    ) -> "SemanticSpace":
        rng = np.random.default_rng(seed)
        v = rng.normal(0.0, 1.0, size=(int(num_lexemes), int(dim))).astype(np.float32)
        r = rng.normal(0.0, 1.0, size=(int(num_slots), int(dim))).astype(np.float32)
        # normalize rows for stable cosine operations
        v = SemanticSpace._row_normalize(v)
        r = SemanticSpace._row_normalize(r)
        return SemanticSpace(v, r)

    @staticmethod
    def _row_normalize(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (x / norms).astype(np.float32)

    def meaning(self, lexeme_index: int, slot_index: int) -> np.ndarray:
        # Compose base vector
        v = self.v_lexeme[int(lexeme_index)]
        r = self.r_slot[int(slot_index)]
        vec = (v + r).astype(np.float32, copy=False)

        # Normalize robustly; handle near-zero or invalid norms by falling back to
        # a stable finite vector derived from lexeme prototype.
        n = float(np.linalg.norm(vec))
        if not np.isfinite(n) or n <= 1e-12:
            # Fallback: prefer lexeme prototype with tiny jitter toward the slot
            vec = v + (1e-6 * r)
            n = float(np.linalg.norm(vec))
            if not np.isfinite(n) or n <= 1e-12:
                vec = v
                n = float(np.linalg.norm(vec))
        if n > 0.0 and np.isfinite(n):
            vec = (vec / n).astype(np.float32)
        else:
            # Final safety: return a normalized lexeme prototype
            vn = float(np.linalg.norm(v))
            vec = (v / (vn if vn > 0.0 else 1.0)).astype(np.float32)
        return vec

    @staticmethod
    def cosine(u: np.ndarray, v: np.ndarray) -> float:
        u = np.asarray(u, dtype=np.float32)
        v = np.asarray(v, dtype=np.float32)
        un = np.linalg.norm(u)
        vn = np.linalg.norm(v)
        if un == 0.0 or vn == 0.0:
            return 0.0
        return float(np.dot(u, v) / (un * vn))

    def nearest_slot(self, vec: np.ndarray) -> int:
        vec = np.asarray(vec, dtype=np.float32)
        n = np.linalg.norm(vec)
        if n > 0.0:
            vec = vec / n
        sims = self.r_slot @ vec
        return int(np.argmax(sims))

    def nearest_lexeme(self, vec: np.ndarray) -> int:
        vec = np.asarray(vec, dtype=np.float32)
        n = np.linalg.norm(vec)
        if n > 0.0:
            vec = vec / n
        sims = self.v_lexeme @ vec
        return int(np.argmax(sims))


def build_space_for_agents(
    agents, dim: int = 8, seed: Optional[int] = None
) -> SemanticSpace:
    """
    Create a global SemanticSpace sized to the first agent's morphology.

    No individual variation is introduced; the same space is intended to be
    shared by all agents.
    """
    if not agents:
        raise ValueError("agents list is empty")
    first = agents[0]
    num_lexemes = len(first.morphology.stem_list)
    num_slots = len(first.morphology.affix_list)
    return SemanticSpace.random_init(
        num_lexemes=num_lexemes, num_slots=num_slots, dim=int(dim), seed=seed
    )


def attach_semantics_to_population(
    population, dim: int = 8, seed: Optional[int] = None
) -> SemanticSpace:
    """
    Build and attach a shared SemanticSpace to all agents in the population.

    Returns the created SemanticSpace.
    """
    space = build_space_for_agents(population.agents, dim=dim, seed=seed)
    # Attach to adults
    for ag in population.agents:
        ag.semantics_space = space
    # Attach to learners if present
    learners = getattr(population, "learners", []) or []
    for lr in learners:
        lr.semantics_space = space
    return space
