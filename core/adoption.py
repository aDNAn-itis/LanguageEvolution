import random
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Tuple
import numpy as np
from collections import Counter


class AdoptionPolicy(ABC):
    """Base class for adoption policies."""

    @abstractmethod
    def __call__(self, *args, **kwargs) -> bool: ...


class BernoulliAdoption(AdoptionPolicy):
    """Per-token probability; here consumed from listener.inbox in batch."""

    def __init__(
        self,
        p: float = 0.01,
        seed: int = None,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
    ) -> None:
        self.p = p
        self.stem_form_is_target = stem_form_is_target
        self.affix_form_is_target = affix_form_is_target

    def __call__(self, *, listener) -> bool:
        inbox: Counter = getattr(listener, "inbox", Counter())
        if not inbox:
            return False
<<<<<<< HEAD

        if random.random() >= self.p:
            return False

        stem_change = (
            listener.morphology.stem_list[stem_index]
            != speaker.morphology.stem_list[stem_index]
        )
        listener.morphology.set_form(
            stem_index,
            affix_index,
            form,
            record_transfer=True,
            stem_change=stem_change,
            stem_form_is_target=self.stem_form_is_target,
            affix_form_is_target=self.affix_form_is_target,
        )
        return True
=======
        changed_any = False
        items = list(inbox.items())
        for (sender_id, stem_id, slot_id, form), count in items:
            speaker = next(
                (
                    a
                    for a in getattr(listener, "other_agents", [])
                    if getattr(a, "idx", None) == sender_id
                ),
                None,
            )
            for _ in range(int(count)):
                if (
                    str(form)
                    != listener.morphology.get_form(int(stem_id), int(slot_id))
                    and random.random() < self.p
                ):
                    stem_change = (
                        listener.morphology.stem_list[int(stem_id)]
                        != speaker.morphology.stem_list[int(stem_id)]
                    )
                    listener.morphology.set_form(
                        int(stem_id),
                        int(slot_id),
                        str(form),
                        record_transfer=True,
                        stem_change=stem_change,
                        stem_form_is_target=self.stem_form_is_target,
                    )
                    changed_any = True
        listener.inbox.clear()
        return changed_any
>>>>>>> 9ae29c5 (refactor subroutine -> scheduler)


class DegreeAdoption(AdoptionPolicy):
    """Per-token probability scaled by speaker degree; consumed from inbox."""

    def __init__(
        self,
        p: float = 0.01,
        seed: int = None,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
    ) -> None:
        self.p = p
        self.stem_form_is_target = stem_form_is_target
        self.affix_form_is_target = affix_form_is_target

    def __call__(self, *, listener) -> bool:
        inbox: Counter = getattr(listener, "inbox", Counter())
        if not inbox:
            return False
<<<<<<< HEAD

        speaker_degree = len(speaker.other_agents)

        p_eff = min(1.0, self.p * max(0, speaker_degree))
        if p_eff <= 0 or random.random() >= p_eff:
            return False

        stem_change = (
            listener.morphology.stem_list[stem_index]
            != speaker.morphology.stem_list[stem_index]
        )
        listener.morphology.set_form(
            stem_index,
            affix_index,
            form,
            record_transfer=True,
            stem_change=stem_change,
            stem_form_is_target=self.stem_form_is_target,
            affix_form_is_target=self.affix_form_is_target,
        )
        return True
=======
        changed_any = False
        items = list(inbox.items())
        for (sender_id, stem_id, slot_id, form), count in items:
            speaker = next(
                (
                    a
                    for a in getattr(listener, "other_agents", [])
                    if getattr(a, "idx", None) == sender_id
                ),
                None,
            )
            for _ in range(int(count)):
                if str(form) != listener.morphology.get_form(
                    int(stem_id), int(slot_id)
                ):
                    speaker_degree = len(getattr(speaker, "other_agents", []) or [])
                    p_eff = min(1.0, self.p * max(0, speaker_degree))
                    if p_eff > 0 and random.random() < p_eff:
                        stem_change = (
                            listener.morphology.stem_list[int(stem_id)]
                            != speaker.morphology.stem_list[int(stem_id)]
                        )
                        listener.morphology.set_form(
                            int(stem_id),
                            int(slot_id),
                            str(form),
                            record_transfer=True,
                            stem_change=stem_change,
                            stem_form_is_target=self.stem_form_is_target,
                        )
                        changed_any = True
        listener.inbox.clear()
        return changed_any
>>>>>>> 9ae29c5 (refactor subroutine -> scheduler)


class SemanticRouter(AdoptionPolicy):
    """Composable wrapper that reroutes (stem, slot) using semantics, then delegates.

    - Works with any existing adoption policy (bernoulli, degree, cumulative, ...).
    - Does not change adoption probability itself; only the target indices and
    donor form can change via routing.
    """

    def __init__(
        self,
        base: object,
        route_slots: bool = True,
        route_lexemes: bool = False,
        route_temperature: float = 0.0,
        route_probability: float = 1.0,
        seed: int = None,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
    ) -> None:
        # base may be a spec dict ({"method": ...}) or an AdoptionPolicy
        if isinstance(base, dict):
            # lazy import of factory to avoid circulars during class definition
            policy = make_policy(dict(base))
        else:
            policy = base
        if not isinstance(policy, AdoptionPolicy):
            raise ValueError(
                "SemanticRouter requires a 'base' adoption policy or spec dict"
            )
        self.base = policy
        self.route_slots = bool(route_slots)
        self.route_lexemes = bool(route_lexemes)
        self.route_temperature = float(route_temperature)
        self.route_probability = max(0.0, min(1.0, float(route_probability)))
        self._rng = random.Random(seed)
        self.stem_form_is_target = stem_form_is_target
        self.affix_form_is_target = affix_form_is_target

    def _select_index(self, prototypes, vec) -> int:
        """Shared selection over a prototype matrix using argmax/softmax.

        - prototypes: 2D array with shape (n_items, dim)
        - vec: query vector; will be normalized if finite/non-zero
        - original_index: fallback index when inputs are not usable
        """
        assert self.route_temperature >= 0.0

        # Ensure normalized query
        vec = np.asarray(vec, dtype=np.float32)
        n = float(np.linalg.norm(vec))
        vec = vec / n
        assert np.isfinite(vec).all()

        # Ensure finite prototypes
        p = np.asarray(prototypes, dtype=np.float32)
        assert p.ndim == 2 and p.shape[1] == vec.shape[0] and np.isfinite(p).all()

        # Cosine similarities reduce to dot products with normalized vectors
        sims = (p * vec).sum(axis=1)
        assert np.isfinite(sims).all()

        # Softmax sampling with temperature
        t = max(1e-6, float(self.route_temperature))
        sims = sims - np.max(sims)
        probs = np.exp(sims / t)
        s = probs.sum()
        probs = probs / s

        r = self._rng.random()
        acc = 0.0
        choice = len(probs) - 1
        for i, p in enumerate(probs):
            acc += float(p)
            if r <= acc:
                choice = i
                break
        return int(choice)

    def _route(self, agent, stem_index: int, affix_index: int) -> Tuple[int, int]:
        space = getattr(agent, "semantics_space", None)
        assert space is not None
        if self._rng.random() > self.route_probability:
            return int(stem_index), int(affix_index)
        m = space.meaning(lexeme_index=int(stem_index), slot_index=int(affix_index))
        s = int(affix_index)
        l = int(stem_index)
        if self.route_slots:
            s = self._choose_slot(space, m)
        if self.route_lexemes:
            l = self._choose_lexeme(space, m)
        return l, s

    def _choose_slot(self, space, vec) -> int:
        if self.route_temperature <= 0.0:
            return space.nearest_slot(vec)
        v = space.r_slot
        return self._select_index(v, vec)

    def _choose_lexeme(self, space, vec) -> int:
        if self.route_temperature <= 0.0:
            return space.nearest_lexeme(vec)
        v = space.v_lexeme
        return self._select_index(v, vec)

    def __call__(self, **kwargs) -> bool:
        # Batch mode: listener-only call
        if set(kwargs.keys()) == {"listener"}:
            listener = kwargs["listener"]
            inbox: Counter = getattr(listener, "inbox", Counter())
            if not inbox:
                return False
            routed: Counter = Counter()
            for (sender_id, stem_id, slot_id, form), count in inbox.items():
                l_idx, s_idx = self._route(listener, int(stem_id), int(slot_id))
                routed[(int(sender_id), int(l_idx), int(s_idx), str(form))] += int(
                    count
                )
            listener.inbox = routed
            # Try base batch call first
            try:
                return bool(self.base(listener=listener))
            except TypeError:
                # Fallback: per-token delegation
                changed_any = False
                items = list(listener.inbox.items())
                for (sender_id, stem_id, slot_id, form), count in items:
                    spk = next(
                        (
                            a
                            for a in getattr(listener, "other_agents", [])
                            if getattr(a, "idx", None) == sender_id
                        ),
                        None,
                    )
                    for _ in range(int(count)):
                        if self.base(
                            speaker=spk,
                            listener=listener,
                            stem_index=int(stem_id),
                            affix_index=int(slot_id),
                            form=str(form),
                        ):
                            changed_any = True
                listener.inbox.clear()
                return changed_any

        # Per-token mode: route then delegate one token
        speaker = kwargs.get("speaker")
        listener = kwargs.get("listener")
        stem_index = kwargs.get("stem_index")
        affix_index = kwargs.get("affix_index")
        form = kwargs.get("form")
        assert listener is not None
        l_idx, s_idx = self._route(listener, int(stem_index), int(affix_index))
        return bool(
            self.base(
                speaker=speaker,
                listener=listener,
                stem_index=int(l_idx),
                affix_index=int(s_idx),
                form=str(form),
            )
        )


class CumulativeAdoption(AdoptionPolicy):
    """Batch adoption: consume listener.inbox, aggregate and decide winners."""

    def __init__(
        self,
        *,
        combine: str = "argmax",
        weight: str = "uniform",
        degree_exponent: float = 1.0,
        clear_inbox_after_adopt: bool = True,
        seed: int = None,
    ) -> None:
        self.combine = str(combine).lower()
        if self.combine not in {"argmax", "sample"}:
            raise ValueError("combine must be 'argmax' or 'sample'")
        self.weight = str(weight).lower()
        if self.weight not in {"uniform", "degree"}:
            raise ValueError("weight must be 'uniform' or 'degree'")
        self.degree_exponent = float(degree_exponent)
        self.clear_inbox_after_adopt = bool(clear_inbox_after_adopt)
        self._rng = random.Random(seed)

    def _token_weight(self, speaker) -> float:
        if self.weight == "uniform":
            return 1.0
        degree = len(getattr(speaker, "other_agents", []) or [])
        return (1.0 + max(0, degree)) ** self.degree_exponent

    def __call__(self, *, listener) -> bool:
        """Batch adoption over listener.inbox applying configured weighting.

        Aggregates by (stem, slot), chooses a winning form (argmax or sample),
        updates morphology once per slot, and clears inbox if configured.
        """
        inbox: Counter = getattr(listener, "inbox", Counter())
        if not inbox:
            return False
        per_slot: dict[tuple[int, int], dict[str, float]] = {}
        top_speaker: dict[tuple[int, int, str], tuple[object, float]] = {}
        # Build a fast lookup from agent id to agent for degree-based weighting
        id_to_agent = {
            getattr(a, "idx", None): a for a in getattr(listener, "other_agents", [])
        }
        for (sender_id, stem_id, slot_id, form), count in inbox.items():
            key = (int(stem_id), int(slot_id))
            per_form = per_slot.setdefault(key, {})
            # Recover speaker object if possible to compute degree-based weight
            spk = id_to_agent.get(sender_id)
            weight_per_token = self._token_weight(spk)
            total_weight = float(count) * float(weight_per_token)
            per_form[str(form)] = per_form.get(str(form), 0.0) + total_weight
            cur_spk, cur_w = top_speaker.get((key[0], key[1], str(form)), (None, 0.0))
            if float(total_weight) > cur_w:
                top_speaker[(key[0], key[1], str(form))] = (spk, float(total_weight))

        changed_any = False
        for (stem_id, slot_id), per_form in per_slot.items():
            if not per_form:
                continue
            if self.combine == "argmax":
                winner = max(per_form.items(), key=lambda it: float(it[1]))[0]
            else:
                forms = list(per_form.keys())
                weights = [max(0.0, float(per_form[f])) for f in forms]
                total = sum(weights)
                if total <= 0.0:
                    continue
                r = self._rng.random() * total
                acc = 0.0
                winner = forms[-1]
                for f, w in zip(forms, weights):
                    acc += w
                    if r <= acc:
                        winner = f
                        break

            current = listener.morphology.get_form(stem_id, slot_id)
            if winner != current:
                spk, _ = top_speaker.get((stem_id, slot_id, winner), (None, 0.0))
                stem_change = (
                    spk is not None
                    and listener.morphology.stem_list[stem_id]
                    != spk.morphology.stem_list[stem_id]
                )
                listener.morphology.set_form(
                    stem_id,
                    slot_id,
                    winner,
                    record_transfer=True,
                    stem_change=bool(stem_change),
                )
                changed_any = True

        if self.clear_inbox_after_adopt:
            listener.inbox.clear()
        return changed_any


_POLICY_REGISTRY: dict[str, type[AdoptionPolicy]] = {
    "bernoulli": BernoulliAdoption,
    "degree": DegreeAdoption,
    "semantic_router": SemanticRouter,
    "cumulative": CumulativeAdoption,
}


def make_policy(cfg: dict) -> AdoptionPolicy:
    """
    cfg example:
      {"method": "bernoulli", "p": 0.05}
    """
    cfg = deepcopy(cfg)  # don’t mutate caller’s dict

    try:
        method = cfg.pop("method")
        cls = _POLICY_REGISTRY[method]
    except KeyError as e:
        raise ValueError(
            f"Unknown adoption policy '{method}'. "
            f"Available: {list(_POLICY_REGISTRY)}"
        ) from e
    return cls(**cfg)  # remaining keys become __init__ kwargs
