from core.adoption import SemanticRouter, AdoptionPolicy
from core.semantics import SemanticSpace


class MinimalMorphology:
    def __init__(self, stems, affixes):
        self.stem_list = list(stems)
        self.affix_list = list(affixes)

    def __deepcopy__(self, memo):
        return type(self)(self.stem_list, self.affix_list)

    def get_form(self, stem_index: int, affix_index: int) -> str:
        return f"{self.stem_list[stem_index]}+{self.affix_list[affix_index]}"

    def set_form(self, stem_index: int, affix_index: int, form: str, **kwargs) -> None:
        # Minimal no-op to satisfy AdoptionPolicy signatures
        pass


class SimpleAgent:
    def __init__(self, idx: int, morphology: MinimalMorphology):
        self.idx = idx
        self.morphology = morphology
        self.semantics_space = None


class RecordingPolicy(AdoptionPolicy):
    def __init__(self, returns: bool = True):
        self.calls = []
        self._returns = bool(returns)

    def __call__(self, speaker, listener, stem_index, affix_index, form) -> bool:
        self.calls.append(
            {
                "speaker": speaker,
                "listener": listener,
                "stem_index": int(stem_index),
                "affix_index": int(affix_index),
                "form": str(form),
            }
        )
        return self._returns


class RecordingMorphology:
    def __init__(self, stems, affixes):
        self.stem_list = list(stems)
        self.affix_list = list(affixes)
        self.forms = [
            [f"{s}+{a}" for a in self.affix_list] for s in self.stem_list
        ]
        self.last_set_indices = None
        self.last_set_form = None

    def __deepcopy__(self, memo):
        return type(self)(self.stem_list, self.affix_list)

    def get_form(self, stem_index: int, affix_index: int) -> str:
        return self.forms[stem_index][affix_index]

    def set_form(self, stem_index: int, affix_index: int, form: str, **kwargs) -> None:
        self.forms[stem_index][affix_index] = form
        self.last_set_indices = (int(stem_index), int(affix_index))
        self.last_set_form = str(form)


class ImmediateAdoptPolicy(AdoptionPolicy):
    def __call__(self, *, speaker, listener, stem_index, affix_index, form) -> bool:
        listener.morphology.set_form(stem_index, affix_index, form, record_transfer=True, stem_change=False)
        return True


def attach_space(agent, num_lexemes, num_slots, dim=4, seed=7):
    space = SemanticSpace.random_init(num_lexemes=num_lexemes, num_slots=num_slots, dim=dim, seed=seed)
    agent.semantics_space = space
    return space


def make_simple_setup(n_lex=3, n_slots=4):
    stems = [f"L{i}" for i in range(n_lex)]
    affs = [f"S{j}" for j in range(n_slots)]
    morph_s = MinimalMorphology(stems, affs)
    morph_l = MinimalMorphology(stems, affs)
    speaker = SimpleAgent(0, morph_s)
    listener = SimpleAgent(1, morph_l)
    return speaker, listener


def test_router_with_zero_route_probability_delegates_identically():
    speaker, listener = make_simple_setup()
    attach_space(listener, num_lexemes=len(listener.morphology.stem_list), num_slots=len(listener.morphology.affix_list))

    base = RecordingPolicy(returns=True)
    router = SemanticRouter(base=base, route_probability=0.0)

    s_idx, a_idx = 1, 2
    form = speaker.morphology.get_form(s_idx, a_idx)
    ret = router(speaker=speaker, listener=listener, stem_index=s_idx, affix_index=a_idx, form=form)

    assert ret is True
    assert len(base.calls) == 1
    call = base.calls[0]
    assert call["speaker"] is speaker and call["listener"] is listener
    assert call["stem_index"] == s_idx and call["affix_index"] == a_idx
    assert call["form"] == form


def test_router_with_routing_disabled_flags_matches_base():
    speaker, listener = make_simple_setup()
    attach_space(listener, num_lexemes=len(listener.morphology.stem_list), num_slots=len(listener.morphology.affix_list))

    base = RecordingPolicy(returns=False)
    router = SemanticRouter(base=base, route_slots=False, route_lexemes=False, route_probability=1.0)

    s_idx, a_idx = 2, 3
    form = speaker.morphology.get_form(s_idx, a_idx)
    ret = router(speaker=speaker, listener=listener, stem_index=s_idx, affix_index=a_idx, form=form)

    assert ret is False
    assert len(base.calls) == 1
    call = base.calls[0]
    assert call["speaker"] is speaker and call["listener"] is listener
    assert call["stem_index"] == s_idx and call["affix_index"] == a_idx
    assert call["form"] == form


def test_router_with_singleton_space_is_identity_even_when_enabled():
    # 1 lexeme x 1 slot ensures nearest selection is the original (0,0)
    stems = ["L0"]
    affs = ["S0"]
    speaker = SimpleAgent(0, MinimalMorphology(stems, affs))
    listener = SimpleAgent(1, MinimalMorphology(stems, affs))
    attach_space(listener, num_lexemes=1, num_slots=1)

    base = RecordingPolicy(returns=True)
    router = SemanticRouter(
        base=base,
        route_slots=True,
        route_lexemes=True,
        route_temperature=0.0,
        route_probability=1.0,
    )

    s_idx, a_idx = 0, 0
    form = speaker.morphology.get_form(s_idx, a_idx)
    ret = router(speaker=speaker, listener=listener, stem_index=s_idx, affix_index=a_idx, form=form)

    assert ret is True
    assert len(base.calls) == 1
    call = base.calls[0]
    assert call["stem_index"] == 0 and call["affix_index"] == 0
    assert call["form"] == form


def test_router_redirects_to_different_indices_when_enabled_and_space_nontrivial():
    # Build a small space where routing deterministically changes the slot for (1,1)
    stems = ["L0", "L1", "L2"]
    affs = ["S0", "S1", "S2"]
    speaker = SimpleAgent(0, RecordingMorphology(stems, affs))
    listener = SimpleAgent(1, RecordingMorphology(stems, affs))

    # Handcrafted unit prototypes (already normalized)
    # Lexeme prototypes: v0->[1,0], v1->[0,1], v2->[-1,0]
    # Slot prototypes:   s0->[1,0], s1->[0,-1], s2->[-1,0]
    # meaning(1,1) ~ v1 + s1 = [0,1] + [0,-1] = [0,0] -> fallback ~ v1 -> [0,1]
    # nearest_slot([0,1]) -> s0 or s2 tie on 0, argmax -> index 0 (different from 1)
    v = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
    r = [[1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]]
    listener.semantics_space = SemanticSpace(v_lexeme=v, r_slot=r)

    # Base policy writes to listener at the routed indices
    base = ImmediateAdoptPolicy()
    router = SemanticRouter(
        base=base,
        route_slots=True,
        route_lexemes=True,
        route_temperature=0.0,
        route_probability=1.0,
    )

    original_l, original_s = 1, 1
    original_form = speaker.morphology.get_form(original_l, original_s)

    router(
        speaker=speaker,
        listener=listener,
        stem_index=original_l,
        affix_index=original_s,
        form=original_form,
    )

    # Expect slot redirected to 0; lexeme remains 1 with these prototypes
    assert listener.morphology.last_set_indices == (1, 0)
    # Route-only behavior: keep the originally heard surface token
    assert listener.morphology.last_set_form == original_form


def test_router_redirects_both_lexeme_and_slot_with_handcrafted_space():
    # Force both indices to change via prototypes that pull meaning toward (0,0)
    stems = ["L0", "L1", "L2"]
    affs = ["S0", "S1", "S2"]
    speaker = SimpleAgent(0, RecordingMorphology(stems, affs))
    listener = SimpleAgent(1, RecordingMorphology(stems, affs))

    # Orthogonal lexeme prototypes and slots configured so that
    # meaning(1,1) = v1 + s1 points near [1,1] which is closest to v0 and s0
    v = [
        [1.0, 0.0],  # L0
        [0.0, 1.0],  # L1
        [-1.0, 0.0],  # L2
    ]
    r = [
        [1.0, 0.0],  # S0
        [1.0, 0.0],  # S1 (same as S0 to break ties toward index 0)
        [0.0, -1.0],  # S2
    ]
    listener.semantics_space = SemanticSpace(v_lexeme=v, r_slot=r)

    base = ImmediateAdoptPolicy()
    router = SemanticRouter(
        base=base,
        route_slots=True,
        route_lexemes=True,
        route_temperature=0.0,
        route_probability=1.0,
    )

    original_l, original_s = 1, 1
    original_form = speaker.morphology.get_form(original_l, original_s)
    router(
        speaker=speaker,
        listener=listener,
        stem_index=original_l,
        affix_index=original_s,
        form=original_form,
    )

    # Both lexeme and slot should redirect to 0
    assert listener.morphology.last_set_indices == (0, 0)
    # Route-only behavior: keep the originally heard surface token
    assert listener.morphology.last_set_form == original_form
    # And the listener's (0,0) cell now contains the speaker's (1,1) form
    assert listener.morphology.get_form(0, 0) == original_form


