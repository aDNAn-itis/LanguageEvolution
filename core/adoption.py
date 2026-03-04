import random
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Tuple
import numpy as np
from collections import Counter
import math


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
        verbose: bool=False,
) -> float:
    enabled = bool(
        getattr(policy, "slot_proportional_weighting", False)
        or getattr(policy, "slot_proportion_weighting", False)
    )
    if enabled:
        s_prop, a_prop = listener.morphology.stem_affix_proportion(
            stem_index=int(stem_index),
            form=str(form),
        )
        # s_prop for now
        prop = (1 - s_prop) * (1 - a_prop)
        # Don't allow the proportion below 0.01:
        prop = max(0.1, prop)
        if verbose:
            print(f"_create_slot_proportion_weighting('{form}') -> {prop}")
        return prop
    return 1.0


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
        **kwargs,
    ) -> None:
        self.p = p
        self.stem_form_is_target = stem_form_is_target
        self.affix_form_is_target = affix_form_is_target
        self.slot_proportional_weighting = slot_proportional_weighting
        self.slot_proportional_weighting_verbose = True
        self.novelty = max(0.0, min(1.0, float(novelty or 0.0)))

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
                        verbose=self.slot_proportional_weighting_verbose,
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
                    adopted = p_eff > 0.0 and random.random() < p_eff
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
                    # If adoption propagates changes beyond this one cell (e.g. stem/affix targets),
                    # mark the resulting current inventory as seen too (still only on adoption).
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
    ) -> None:
        self.p = p
        self.stem_form_is_target = stem_form_is_target
        self.affix_form_is_target = affix_form_is_target
        self.slot_proportional_weighting = slot_proportional_weighting
        self.slot_proportional_weighting_verbose = True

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
                        verbose=self.slot_proportional_weighting_verbose,
                    )
                    self.slot_proportional_weighting_verbose = False
                    p_eff = min(1.0, self.p * max(0, speaker_degree)) * weighting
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
                            affix_form_is_target=self.affix_form_is_target,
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


_POLICY_REGISTRY: dict[str, type[AdoptionPolicy]] = {
    "bernoulli": BernoulliAdoption,
    "degree": DegreeAdoption,
    "semantic_router": SemanticRouter,
    "cumulative": CumulativeAdoption,
    "objective": ObjectiveAdoption,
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
