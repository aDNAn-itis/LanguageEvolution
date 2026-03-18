import random
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Optional, Set, Tuple
import numpy as np
from collections import Counter, defaultdict
from numpy.random import Generator
import math

from core.forms.utils import stem_and_affix, make_form, rem_accent
from core.forms.wordforms import strings_to_signature


def _get_seen_set(listener) -> set[tuple[int, int, str]]:
    """Return (and lazily create) the listener novelty memory.

    We track only *seen/unseen* (no frequency), keyed by (stem_id, slot_id, form).
    """
    s = getattr(listener, "seen_forms", None)
    if s is None:
        s = set()
        try:
            setattr(listener, "seen_forms", s)
        except Exception:
            # Listener may be an immutable dummy; fall back to a local set.
            pass
    return s


class AdoptionPolicy(ABC):
    """Base class for adoption policies."""

    @abstractmethod
    def __call__(self, *args, **kwargs) -> bool: ...


def _create_slot_proportion_weighting(
        policy: AdoptionPolicy,
        listener: "Agent",
        stem_index: int,
        form: str,
        stem_form_is_target: bool=False,
        affix_form_is_target: bool=False,
        verbose: bool=False,
        sigmoid_scale: float=100,
) -> float:
    enabled = bool(
        getattr(policy, "slot_proportional_weighting", False)
        or getattr(policy, "slot_proportion_weighting", False)
        or not (stem_form_is_target or affix_form_is_target)
    )

    def sigmoid(p, scale=sigmoid_scale):
        p = (p - 0.5) * scale
        return 1 / (1 + math.exp(-p))

    if enabled:
        s_prop, a_prop = listener.morphology.stem_affix_proportion(
            stem_index=int(stem_index),
            form=str(form),
        )
        s_prop = sigmoid(s_prop) if stem_form_is_target else 0.0
        a_prop = sigmoid(a_prop) if affix_form_is_target else 0.0
        prop = (1 - s_prop) * (1 - a_prop)
        if verbose:
            print(f"_create_slot_proportion_weighting('{form}') -> {prop}")
        return prop
    return 1.0


def _adopt_forms_from_same_class(
        listener: "Agent",
        speaker: "Agent",
        stem_id: int,
        slot_id: int,
        stem_form_is_target: bool,
        affix_form_is_target: bool,
        verbose: bool = False,
        seen: Optional[Set[Tuple[int, str]]] = None,
        prob: float = 1.0,
        rng: Generator = None,
) -> bool:
    cohorts = speaker.morphology.class_cohorts(stem_id)
    cohorts = cohorts.union(listener.morphology.class_cohorts(stem_id))
    for cohort_id in cohorts:
        if rng.random() >= prob:
            continue
        speaker_form = speaker.morphology.get_form(cohort_id, slot_id)
        listener_form = listener.morphology.get_form(cohort_id, slot_id)
        if speaker_form == listener_form:
            continue
        stem_change = (
            listener.morphology.stem_list[int(cohort_id)]
            != speaker.morphology.stem_list[int(cohort_id)]
        )
        listener.morphology.set_form(
            cohort_id,
            slot_id,
            speaker_form,
            record_transfer=True,
            stem_change=stem_change,
            stem_form_is_target=stem_form_is_target,
            affix_form_is_target=affix_form_is_target,
        )
        if seen:
            seen.add((int(cohort_id), int(slot_id), speaker_form))
        if verbose:
            msg = (
                "_adopt_forms_from_same_class: "
                f"`{listener_form}` (listener {listener.idx}) replaced by "
                f"`{speaker_form}` (speaker {speaker.idx})"
            )
            print(msg)
    verbose = False
    return verbose


class BernoulliAdoption(AdoptionPolicy):
    """Per-token probability; here consumed from listener.inbox in batch."""

    def __init__(
        self,
        p: float = 0.01,
        seed: int = None,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
        slot_proportional_weighting: bool = False,
        # Optional novelty bias (off by default).
        # Single parameter controls both:
        # - unseen form: p_eff = p * (1 + novelty)
        # - seen form:   p_eff = p * (1 - novelty)
        # Clamped into [0, 1]. novelty is clamped into [0, 1].
        novelty: float = 0.0,
        sigmoid_scale: float = 100,
        **kwargs,
    ) -> None:
        self.p = p
        self._rng = random.Random(seed)
        self.stem_form_is_target = stem_form_is_target
        self.affix_form_is_target = affix_form_is_target
        self.slot_proportional_weighting = slot_proportional_weighting
        self.slot_proportional_weighting_verbose = True
        self.novelty = max(0.0, min(1.0, float(novelty or 0.0)))
        self.sigmoid_scale = sigmoid_scale
        self.adopt_forms_from_same_class_verbose = True

    def __call__(self, *, listener) -> bool:
        inbox: Counter = getattr(listener, "inbox", Counter())
        if not inbox:
            return False
        changed_any = False
        seen = _get_seen_set(listener)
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
                f = str(form)
                current = listener.morphology.get_form(int(stem_id), int(slot_id))
                if f != current:
                    is_novel = (int(stem_id), int(slot_id), f) not in seen
                    weighting = _create_slot_proportion_weighting(
                        policy=self,
                        listener=listener,
                        stem_index=int(stem_id),
                        form=current,
                        stem_form_is_target=self.stem_form_is_target,
                        affix_form_is_target=self.affix_form_is_target,
                        verbose=self.slot_proportional_weighting_verbose,
                        sigmoid_scale=self.sigmoid_scale,
                    )
                    self.slot_proportional_weighting_verbose = False
                    p_eff = min(
                        1.0,
                        max(
                            0.0,
                            float(self.p)
                            * ((1.0 + self.novelty) if is_novel else (1.0 - self.novelty)),
                        ),
                    ) * weighting
                    adopted = p_eff > 0.0 and self._rng.random() < p_eff
                    record_stats = getattr(listener, "record_adoption_stats", None)
                    if callable(record_stats):
                        record_stats(is_novel=is_novel, adopted=adopted, p_eff=p_eff)
                    if not adopted:
                        continue
                    stem_change = (
                        listener.morphology.stem_list[int(stem_id)]
                        != speaker.morphology.stem_list[int(stem_id)]
                    )
                    listener.morphology.set_form(
                        int(stem_id),
                        int(slot_id),
                        f,
                        record_transfer=True,
                        stem_change=stem_change,
                        stem_form_is_target=self.stem_form_is_target,
                        affix_form_is_target=self.affix_form_is_target,
                    )
                    # Mark as "seen" only upon successful adoption.
                    seen.add((int(stem_id), int(slot_id), f))
                    # Adds forms for the comparable slots of any words in the
                    # same class, if classes are defined.
                    self.adopt_forms_from_same_class_verbose = (
                        _adopt_forms_from_same_class(
                            listener=listener,
                            speaker=speaker,
                            stem_id=int(stem_id),
                            slot_id=int(slot_id),
                            stem_form_is_target=self.stem_form_is_target,
                            affix_form_is_target=self.affix_form_is_target,
                            verbose=self.adopt_forms_from_same_class_verbose,
                            seen=seen,
                            prob=p_eff,
                            rng=self._rng,
                        )
                    )
                    # If adoption propagates changes beyond this one cell
                    # (e.g. stem/affix targets), mark the resulting current
                    # inventory as seen too (still only on adoption).
                    mark_all = getattr(listener, "mark_current_forms_seen", None)
                    if callable(mark_all):
                        mark_all()
                    changed_any = True

        listener.inbox.clear()
        return changed_any


class DegreeAdoption(AdoptionPolicy):
    """Per-token probability scaled by speaker degree; consumed from inbox."""

    def __init__(
        self,
        p: float = 0.01,
        seed: int = None,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
        slot_proportional_weighting: bool = False,
        sigmoid_scale: float = 100,
    ) -> None:
        self.p = p
        self._rng = random.Random(seed)
        self.stem_form_is_target = stem_form_is_target
        self.affix_form_is_target = affix_form_is_target
        self.slot_proportional_weighting = slot_proportional_weighting
        self.slot_proportional_weighting_verbose = True
        self.sigmoid_scale = sigmoid_scale
        self.adopt_forms_from_same_class_verbose = True

    def __call__(self, *, listener) -> bool:
        inbox: Counter = getattr(listener, "inbox", Counter())
        if not inbox:
            return False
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
                current = listener.morphology.get_form(int(stem_id), int(slot_id))
                if str(form) != current:
                    speaker_degree = len(getattr(speaker, "other_agents", []) or [])
                    weighting = _create_slot_proportion_weighting(
                        policy=self,
                        listener=listener,
                        stem_index=int(stem_id),
                        form=current,
                        stem_form_is_target=self.stem_form_is_target,
                        affix_form_is_target=self.affix_form_is_target,
                        verbose=self.slot_proportional_weighting_verbose,
                        sigmoid_scale=self.sigmoid_scale,
                    )
                    self.slot_proportional_weighting_verbose = False
                    p_eff = min(1.0, self.p * max(0, speaker_degree)) * weighting
                    if p_eff > 0 and self._rng.random() < p_eff:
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
                            affix_form_is_target=self.affix_form_is_target,
                        )
                        # Adds forms for the comparable slots of any words in the
                        # same class, if classes are defined.
                        self.adopt_forms_from_same_class_verbose = (
                            _adopt_forms_from_same_class(
                                listener=listener,
                                speaker=speaker,
                                stem_id=int(stem_id),
                                slot_id=int(slot_id),
                                stem_form_is_target=self.stem_form_is_target,
                                affix_form_is_target=self.affix_form_is_target,
                                verbose=self.adopt_forms_from_same_class_verbose,
                                seen=None,
                                prob=p_eff,
                                rng=self._rng,
                            )
                        )

                        changed_any = True
        listener.inbox.clear()
        return changed_any


class SemanticRouter(AdoptionPolicy):
    """Composable wrapper that reroutes (stem, slot) using semantics, then delegates.

    - Works with any existing adoption policy (bernoulli, degree, cumulative, ...).
    - Does not change adoption probability itself; only the target indices and
    donor form can change via routing.
    """

    def __init__(
        self,
        base: dict = None,
        route_slots: bool = True,
        route_lexemes: bool = False,
        route_temperature: float = 0.0,
        route_probability: float = 1.0,
        seed: int = None,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
        **kwargs,
    ) -> None:
        # base may be a spec dict ({"method": ...}) or an AdoptionPolicy
        if isinstance(base, dict):
            # lazy import of factory to avoid circulars during class definition
            policy = make_policy(dict(base))
        else:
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
        combine: str = "argmax",
        weight: str = "uniform",
        degree_exponent: float = 1.0,
        clear_inbox_after_adopt: bool = True,
        seed: int = None,
        **kwargs,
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


class ObjectiveAdoption(AdoptionPolicy):
    """
    Batch adoption guided by ΔJ = λ_fit ΔL_fit + λ_H ΔH + λ_k ΔE[k-1] + λ_sig ΔC_sig.

    - Aggregates listener.inbox exactly like CumulativeAdoption (uniform or degree weights).
    - For each (stem, slot), proposes a winner form (argmax or sample over aggregated mass).
    - Computes ΔJ using Morphology.signature_probs and stem_probabilities.
    - Accepts greedily or via Metropolis.
    - Calls Morphology.set_form(...) on accept (so your system keeps recording transfers, etc.).
    """

    def __init__(
        self,
        weight: str = "uniform",  # "uniform" | "degree"
        degree_exponent: float = 1.0,
        combine: str = "argmax",  # "argmax" | "sample"
        accept: str = "greedy",  # "greedy" | "metropolis"
        temperature: float = 0.0,  # used if accept == "metropolis"
        lambda_fit: float = 1.0,
        lambda_H: float = 0.05,
        lambda_k: float = 0.1,
        lambda_sig: float = 0.02,
        eps: float = 1e-6,
        stem_form_is_target: bool = False,
        affix_form_is_target: bool = False,
        clear_inbox_after_adopt: bool = True,
        seed: int = None,
        **kwargs,
    ) -> None:
        self.weight = weight.lower()
        assert self.weight in {"uniform", "degree"}
        self.degree_exponent = float(degree_exponent)

        self.combine = combine.lower()
        assert self.combine in {"argmax", "sample"}

        self.accept = accept.lower()
        assert self.accept in {"greedy", "metropolis"}
        self.temperature = float(max(0.0, temperature))

        self.lambda_fit = float(lambda_fit)
        self.lambda_H = float(lambda_H)
        self.lambda_k = float(lambda_k)
        self.lambda_sig = float(lambda_sig)
        self.eps = float(eps)

        self.stem_form_is_target = bool(stem_form_is_target)
        self.affix_form_is_target = bool(affix_form_is_target)
        self.clear_inbox_after_adopt = bool(clear_inbox_after_adopt)
        self._rng = random.Random(seed)

    def _token_weight(self, speaker) -> float:
        if self.weight == "uniform":
            return 1.0
        degree = len(getattr(speaker, "other_agents", []) or [])
        return (1.0 + max(0, degree)) ** self.degree_exponent

    def _k_of_signature(self, sigma) -> int:
        return len(set(sigma))

    def _row_signature_after(self, morph, stem_id: int, slot_id: int, new_form: str):
        """Compute σ_ell' by cloning the row's forms and overriding one slot (no mutation)."""
        stem = morph.stem_list[int(stem_id)]
        forms = list(morph.word_forms[stem].forms)
        forms[int(slot_id)] = str(new_form)
        return morph.signature_from_slots(forms)

    def _delta_entropy(self, morph, old_sig, new_sig, w_ell: float, W: float) -> float:
        if old_sig == new_sig:
            return 0.0
        mass = morph.signature_probs  # maps σ -> mass (∑ w_ell)
        a = float(mass.get(old_sig, 0.0))
        b = float(mass.get(new_sig, 0.0))
        pa, pb = a / W, b / W
        pa_p, pb_p = (a - w_ell) / W, (b + w_ell) / W

        def h(p):
            return 0.0 if p <= 0.0 else p * math.log(p)

        return -((h(pa_p) - h(pa)) + (h(pb_p) - h(pb)))

    def _delta_k_expectation(self, old_sig, new_sig, w_ell: float, W: float) -> float:
        if old_sig == new_sig:
            return 0.0
        k_old = self._k_of_signature(old_sig)
        print(old_sig)
        print(k_old)
        k_new = self._k_of_signature(new_sig)
        print(new_sig)
        print(k_new)
        return (w_ell / W) * (k_new - k_old)

    def _delta_csig(self, morph, old_sig, new_sig, w_ell: float, W: float) -> float:
        if old_sig == new_sig:
            return 0.0
        mass = morph.signature_probs
        a = float(mass.get(old_sig, 0.0))
        b = float(mass.get(new_sig, 0.0))
        pa, pb = a / W, b / W
        pa_p, pb_p = (a - w_ell) / W, (b + w_ell) / W
        eps = self.eps

        def L(p):
            return -math.log(max(p + eps, eps))

        return (L(pa_p) - L(pa)) + (L(pb_p) - L(pb))

    def __call__(self, *, listener) -> bool:
        inbox: Counter = getattr(listener, "inbox", Counter())
        if not inbox:
            return False

        morph = listener.morphology
        id_to_agent = {
            getattr(a, "idx", None): a for a in getattr(listener, "other_agents", [])
        }

        # Aggregate (stem, slot) -> {form: total_mass}, identical structure to CumulativeAdoption
        per_slot: dict[tuple[int, int], dict[str, float]] = {}
        top_speaker: dict[tuple[int, int, str], tuple[object, float]] = {}
        total_vote_mass = 0.0

        for (sender_id, stem_id, slot_id, form), count in inbox.items():
            key = (int(stem_id), int(slot_id))
            per_form = per_slot.setdefault(key, {})
            spk = id_to_agent.get(sender_id)
            wt = self._token_weight(spk)
            mass = float(count) * float(wt)
            fstr = str(form)
            per_form[fstr] = per_form.get(fstr, 0.0) + mass
            total_vote_mass += mass
            cur_spk, cur_w = top_speaker.get((key[0], key[1], fstr), (None, 0.0))
            if mass > cur_w:
                top_speaker[(key[0], key[1], fstr)] = (spk, mass)

        if total_vote_mass <= 0.0:
            if self.clear_inbox_after_adopt:
                listener.inbox.clear()
            return False

        changed_any = False
        W = float(sum(morph.stem_probabilities))  # usually 1.0 if zipf() normalized

        for (stem_id, slot_id), per_form in per_slot.items():
            if not per_form:
                continue

            # Choose a candidate winner at this cell
            if self.combine == "argmax":
                candidate, cand_mass = max(
                    per_form.items(), key=lambda it: float(it[1])
                )
            else:  # sample
                forms = list(per_form.keys())
                weights = [max(0.0, float(per_form[f])) for f in forms]
                tot = sum(weights)
                if tot <= 0.0:
                    continue
                r = self._rng.random() * tot
                acc = 0.0
                candidate = forms[-1]
                cand_mass = None
                for f, w in zip(forms, weights):
                    acc += w
                    if r <= acc:
                        candidate = f
                        cand_mass = w
                        break

            current = morph.get_form(int(stem_id), int(slot_id))
            if candidate == current:
                continue

            # Fit delta: favor explaining more of the local inbox mass
            cur_mass = float(per_form.get(current, 0.0))
            dL_fit = -(cand_mass - cur_mass) / max(total_vote_mass, 1.0)

            # Read current row’s signature and weight
            ell = int(stem_id)
            w_ell = float(morph.stem_probabilities[ell])
            old_sigma = morph.signatures[
                ell
            ]  # computed by _compute_signatures_and_paradigms()

            # Hypothetical new signature from overriding one slot with candidate
            new_sigma = self._row_signature_after(morph, ell, int(slot_id), candidate)

            # Objective deltas
            dH = self._delta_entropy(morph, old_sigma, new_sigma, w_ell, W)
            dK = self._delta_k_expectation(old_sigma, new_sigma, w_ell, W)
            dCs = self._delta_csig(morph, old_sigma, new_sigma, w_ell, W)

            dJ = (
                self.lambda_fit * dL_fit
                + self.lambda_H * dH
                + self.lambda_k * dK
                + self.lambda_sig * dCs
            )

            # Accept rule
            accept = False
            if self.accept == "greedy" or self.temperature <= 0.0:
                accept = dJ < 0.0
            else:
                prob = math.exp(-dJ / max(self.temperature, 1e-9))
                accept = self._rng.random() < min(1.0, prob)

            if not accept:
                continue

            # Commit: mutate morphology and let it recompute signatures/paradigms
            spk, _ = top_speaker.get(
                (int(stem_id), int(slot_id), str(candidate)), (None, 0.0)
            )
            stem_change = (
                spk is not None
                and morph.stem_list[int(stem_id)]
                != spk.morphology.stem_list[int(stem_id)]
            )
            morph.set_form(
                int(stem_id),
                int(slot_id),
                str(candidate),
                record_transfer=True,
                stem_change=bool(stem_change),
                stem_form_is_target=self.stem_form_is_target,
                affix_form_is_target=self.affix_form_is_target,
            )
            changed_any = True

        if self.clear_inbox_after_adopt:
            listener.inbox.clear()
        return changed_any


class StructuredAdoption(AdoptionPolicy):
    """Template-level batch adoption minimising λ·error + (1−λ)·memory.

    Agents reason over stem-alternation templates (signatures) rather than
    individual (stem, slot) cells. For each lexeme with enough heard slots the
    policy:

    1. Aggregates the inbox into best-heard-form-per-slot (argmax over mass).
    2. Enumerates candidate templates (all unique signatures already in the
       agent's morphology, plus the "natural" template derived from the heard
       stems).
    3. Scores each candidate with
       ``cost(T) = λ·error(T) + (1−λ)·memory(T)`` where
       ``error(T)`` = fraction of heard slots where the predicted form ≠ heard
       form, and ``memory(T) = (k(T) + I_novel(T)) / (n_slots + 1)``,
       with k(T) = number of distinct stem classes in T and I_novel ∈ {0,1}.
    4. Adopts the winner template: heard slots are set directly; unheard slots
       are optionally reconstructed (``generalize=True``) by applying the
       winning stem to the existing surface affix.

    Parameters
    ----------
    lam : float
        λ ∈ [0, 1]. Weight on the error term. (1−λ) weights memory.
        λ=1 → pure error minimisation (memorise everything heard).
        λ=0 → pure memory minimisation (maximally regularise).
    generalize : bool
        When True, unheard slots are reconstructed from the winning template
        (full paradigm levelling). When False, only heard slots are updated.
    min_heard_slots : int
        Skip lexemes whose inbox contains fewer than this many distinct slots.
    clear_inbox_after_adopt : bool
        Clear ``listener.inbox`` after processing (default True).
    seed : int | None
        Unused (reserved for future stochastic tie-breaking).
    """

    def __init__(
        self,
        lam: float = 0.5,
        generalize: bool = True,
        min_heard_slots: int = 1,
        clear_inbox_after_adopt: bool = True,
        seed: int = None,
        **kwargs,
    ) -> None:
        self.lam = float(max(0.0, min(1.0, float(lam))))
        self.generalize = bool(generalize)
        self.min_heard_slots = int(min_heard_slots)
        self.clear_inbox_after_adopt = bool(clear_inbox_after_adopt)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_J(
        self,
        morph,
        heard_per_lexeme: dict,
        n_slots: int,
        template_inventory: set,
    ) -> float:
        """Compute J = mean_l [λ·error_l + (1−λ)·memory_l] over all lexemes.

        error_l = fraction of heard slots that differ from current forms.
        memory_l = (k(T_l) + I_novel(T_l)) / (n_slots + 1).
        """
        n_stems = len(morph.stem_list)
        if n_stems == 0:
            return 0.0
        total = 0.0
        for stem_id in range(n_stems):
            T_l = morph.signatures[stem_id]
            heard = heard_per_lexeme.get(stem_id, {})
            # error_l
            if heard:
                errors = sum(
                    1
                    for j, hf in heard.items()
                    if morph.get_form(stem_id, j) != hf
                )
                error_l = errors / len(heard)
            else:
                error_l = 0.0
            # memory_l
            k_l = len(set(T_l))
            I_novel = 0 if T_l in template_inventory else 1
            memory_l = (k_l + I_novel) / (n_slots + 1)
            total += self.lam * error_l + (1.0 - self.lam) * memory_l
        return total / n_stems

    # ------------------------------------------------------------------
    # Main call
    # ------------------------------------------------------------------

    def __call__(self, *, listener) -> bool:
        inbox: Counter = getattr(listener, "inbox", Counter())
        if not inbox:
            return False

        morph = listener.morphology
        n_slots = len(morph.affix_list)
        if n_slots == 0:
            if self.clear_inbox_after_adopt:
                listener.inbox.clear()
            return False

        boundary = morph.boundary

        # Template inventory at the start of this tick (used for novelty).
        initial_templates: set = set(morph.signatures)

        # ----------------------------------------------------------------
        # Step 1 — Aggregate inbox: stem_id → slot_id → form → mass
        # ----------------------------------------------------------------
        per_lexeme: dict[int, dict[int, dict[str, float]]] = {}
        for (sender_id, stem_id, slot_id, form), count in inbox.items():
            sid = int(stem_id)
            slid = int(slot_id)
            slot_dict = per_lexeme.setdefault(sid, {}).setdefault(slid, {})
            fstr = str(form)
            slot_dict[fstr] = slot_dict.get(fstr, 0.0) + float(count)

        # Best heard form per slot per lexeme (argmax).
        heard_per_lexeme: dict[int, dict[int, str]] = {
            sid: {
                slid: max(form_masses, key=form_masses.__getitem__)
                for slid, form_masses in slot_dict.items()
            }
            for sid, slot_dict in per_lexeme.items()
        }

        # J_before
        j_before = self._compute_J(morph, heard_per_lexeme, n_slots, initial_templates)

        changed_any = False

        # ----------------------------------------------------------------
        # Step 2 — Per lexeme
        # ----------------------------------------------------------------
        for stem_id_int, heard_forms in heard_per_lexeme.items():
            if len(heard_forms) < self.min_heard_slots:
                continue
            if stem_id_int >= len(morph.stem_list):
                continue

            # Current surface affixes and raw stems per slot.
            surface_affixes: dict[int, str] = {}
            current_raw_stems: dict[int, str] = {}
            for j in range(n_slots):
                cf = morph.get_form(stem_id_int, j)
                s, a = stem_and_affix(cf, boundary=boundary)
                surface_affixes[j] = a
                current_raw_stems[j] = s

            current_deac_stems = {j: rem_accent(s) for j, s in current_raw_stems.items()}

            # Heard stems — raw (for form construction) and deaccented (for signatures).
            heard_raw_stems: dict[int, str] = {}
            heard_deac_stems: dict[int, str] = {}
            for j, hf in heard_forms.items():
                s, _ = stem_and_affix(hf, boundary=boundary)
                heard_raw_stems[j] = s
                heard_deac_stems[j] = rem_accent(s)

            # Natural template: heard deac stems for heard slots, current otherwise.
            natural_stems_deac = [
                heard_deac_stems.get(j, current_deac_stems[j]) for j in range(n_slots)
            ]
            natural_template = strings_to_signature(natural_stems_deac)

            # Candidate templates.
            candidates = initial_templates | {natural_template}

            # --------------------------------------------------------
            # Evaluate each candidate template
            # --------------------------------------------------------
            best_T = None
            best_cost = float("inf")
            best_raw_stems_for_T: dict[int, str] = {}

            for T in candidates:
                # Group heard raw stems by equivalence class.
                class_to_raw: dict[int, list] = defaultdict(list)
                for j in range(n_slots):
                    if j in heard_raw_stems:
                        class_to_raw[T[j]].append(heard_raw_stems[j])

                # Best raw stem per class: majority vote, fallback to current.
                stem_by_class: dict[int, str] = {}
                for c in set(T):
                    if class_to_raw[c]:
                        votes = Counter(class_to_raw[c])
                        stem_by_class[c] = votes.most_common(1)[0][0]
                    else:
                        for j in range(n_slots):
                            if T[j] == c:
                                stem_by_class[c] = current_raw_stems[j]
                                break

                # error(T)
                n_heard = len(heard_forms)
                errors = 0
                for j, hf in heard_forms.items():
                    predicted = make_form(
                        stem_by_class[T[j]], surface_affixes[j], boundary=boundary
                    )
                    if predicted != hf:
                        errors += 1
                error_T = errors / n_heard

                # memory(T)
                k_T = len(set(T))
                I_novel = 0 if T in initial_templates else 1
                memory_T = (k_T + I_novel) / (n_slots + 1)

                cost = self.lam * error_T + (1.0 - self.lam) * memory_T
                if cost < best_cost:
                    best_cost = cost
                    best_T = T
                    best_raw_stems_for_T = dict(stem_by_class)

            if best_T is None:
                continue

            # --------------------------------------------------------
            # Apply winner template
            # --------------------------------------------------------
            # Heard slots: adopt directly (record_transfer=True).
            for j, hf in heard_forms.items():
                current = morph.get_form(stem_id_int, j)
                if hf != current:
                    morph.set_form(stem_id_int, j, hf, record_transfer=True)
                    changed_any = True

            # Unheard slots: reconstruct if generalize=True (record_transfer=False).
            if self.generalize:
                for j in range(n_slots):
                    if j not in heard_forms:
                        new_form = make_form(
                            best_raw_stems_for_T[best_T[j]],
                            surface_affixes[j],
                            boundary=boundary,
                        )
                        current = morph.get_form(stem_id_int, j)
                        if new_form != current:
                            morph.set_form(stem_id_int, j, new_form, record_transfer=False)
                            changed_any = True

        # ----------------------------------------------------------------
        # J_after — uses updated forms and the updated template inventory.
        # ----------------------------------------------------------------
        j_after = self._compute_J(morph, heard_per_lexeme, n_slots, set(morph.signatures))

        # Store in agent adoption stats (read by population.compute_system_rewards).
        adoption_stats = getattr(listener, "_adoption_stats", None)
        if adoption_stats is not None:
            adoption_stats["objective_j_before"] = float(j_before)
            adoption_stats["objective_j_after"] = float(j_after)

        if self.clear_inbox_after_adopt:
            listener.inbox.clear()
        return changed_any


_POLICY_REGISTRY: dict[str, type[AdoptionPolicy]] = {
    "bernoulli": BernoulliAdoption,
    "degree": DegreeAdoption,
    "semantic_router": SemanticRouter,
    "cumulative": CumulativeAdoption,
    "objective": ObjectiveAdoption,
    "structured": StructuredAdoption,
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
