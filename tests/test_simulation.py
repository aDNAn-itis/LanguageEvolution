"""Tests for Simulation using the real network builder (core.network)."""

from typing import List, Dict, Any

import networkx as nx
from absl import logging
from absl.testing import absltest

import core.simulation as sim_mod
from core.simulation import Simulation
import core.population as pop_mod
from core.population import Population
from core.agent import Agent
import core.forms.morphology as morph
from core.forms.utils import stem_and_affix, make_form
from core.phonology.phonrules import Cascade


# ----------------- helpers -----------------


def make_small_morph() -> morph.Morphology:
    """3 lexemes × 3 slots morphology with empty cascade."""
    stems = ["wug", "blick", "narp"]
    affixes = ["-a", "-b", "-c"]
    slot_freqs = [1.0, 1.0, 1.0]
    return morph.Morphology(
        stem_list=stems,
        affix_list=affixes,
        slot_frequencies=slot_freqs,
        cascade=Cascade(*[]),
    )


def alt_form(form: str) -> str:
    base, suf = stem_and_affix(form)
    return make_form(base + "_ALT", suf)


# ------- Minimal scheduler & collector test doubles (keep real network) -------


class SchedulerStub:
    """Deterministic scheduler: one emit group (all agents), configurable mode/order."""

    def __init__(
        self, *, n: int, update_mode: str = "barrier", refine_order: List[int] = None
    ):
        self.n = n
        self.update_mode = str(update_mode)
        self._refine = list(range(n)) if refine_order is None else list(refine_order)

    def plan_step(self, t: int) -> Dict[str, Any]:
        return {
            "emit_groups": [list(range(self.n))],
            "update_mode": self.update_mode,
            "refine_order": self._refine,
        }


def make_scheduler_stub(*, kind: str, n: int, seed=None, **cfg) -> SchedulerStub:
    # honor "update_mode" and optional "refine_order" from cfg
    return SchedulerStub(
        n=n,
        update_mode=cfg.get("update_mode", "barrier"),
        refine_order=cfg.get("refine_order"),
    )


class CollectorStub:
    """Records calls for assertions; no I/O."""

    def __init__(self, **kwargs):
        self.ticks: List[int] = []
        self.finalised = False

    def report_tick(self, population: Population, t: int) -> None:
        assert isinstance(population, Population)
        self.ticks.append(int(t))

    def finalise_reports(self) -> None:
        self.finalised = True


# ------- population_utils-compatible stubs (signatures & semantics) ---------


def build_morphologies_with_cache_stub(
    num_agents: int,
    language_params: dict,
    rng,
    cache_params: dict = None,
    seed: int = None,
) -> List[morph.Morphology]:
    """Return lightweight morphologies; ignore language_params/cache for tests."""
    return [make_small_morph() for _ in range(int(num_agents))]


def make_blank_morphology_like_stub(src: morph.Morphology) -> morph.Morphology:
    """Mirror real 'blank': same structure, empty forms, reset signatures."""
    m = morph.Morphology(
        stem_list=list(src.stem_list),
        affix_list=list(src.affix_list),
        cascade=src.cascade,
        slot_frequencies=list(src.slot_probabilities),
    )
    for stem in m.stem_list:
        wf = m.word_forms[stem]
        new_forms = [morph.make_form("", "") for _ in range(len(wf.forms))]
        wf.set_forms(new_forms, reset_signature=True)
    m._compute_signatures_and_paradigms()
    m.transfers = [0] * len(m.stem_list)
    m.stem_changes = [False] * len(m.stem_list)
    return m


# ----------------- tests -----------------


class SimulationTester(absltest.TestCase):
    def setUp(self):
        super().setUp()
        # Patch scheduler + collector in the simulation module under test.
        self._orig_make_sched = sim_mod.make_scheduler
        self._orig_collector = sim_mod.DataCollector
        sim_mod.make_scheduler = make_scheduler_stub
        sim_mod.DataCollector = CollectorStub

        # Patch ONLY the population_utils functions used inside core.population.
        self._orig_build = pop_mod.util_build_morphologies_with_cache
        self._orig_blank = pop_mod.util_make_blank_morphology_like
        pop_mod.util_build_morphologies_with_cache = build_morphologies_with_cache_stub
        pop_mod.util_make_blank_morphology_like = make_blank_morphology_like_stub

    def tearDown(self):
        # Restore originals
        sim_mod.make_scheduler = self._orig_make_sched
        sim_mod.DataCollector = self._orig_collector
        pop_mod.util_build_morphologies_with_cache = self._orig_build
        pop_mod.util_make_blank_morphology_like = self._orig_blank
        super().tearDown()

    def _mk_sim(
        self,
        *,
        n_agents=3,
        sched_mode="barrier",
        refine_order=None,
        events=None,
        ilm=None,
    ) -> Simulation:
        return Simulation(
            iterations=3,
            scheduler_params={
                "kind": "test",
                "update_mode": sched_mode,
                "refine_order": refine_order or list(range(n_agents)),
            },
            events=events or {},
            collector_params={},
            population_params={
                "num_agents": n_agents,
                "utterance_length": 1,
                "agent_params": {
                    "adoption_params": {
                        "method": "bernoulli",
                        "p": 1.0,
                    },  # adopt deterministically
                    "compression_params": {"method": "drastic", "thresh": 1.0},
                    "contact_policy_params": {"method": "broadcast"},
                },
                # real network builder (complete graph for partner selection simplicity)
                "network_params": {"kind": "complete", "num_components": 1},
                # language_params ignored by our stub builder; provide a minimal shell anyway
                "language_params": {},
                "seed": 7,
            },
            ilm_params=ilm or None,
        )

    def test_step_barrier_adoption_applies_after_delivery(self):
        """Barrier mode: emit to all, then adopt for everyone."""
        logging.info("test_step_barrier_adoption_applies_after_delivery()")
        sim = self._mk_sim(sched_mode="barrier")
        pop = sim.population

        # Make agent 0 have a different form at a known cell; others untouched.
        stem_id, slot_id = 0, 0
        changed_form = alt_form(pop.agents[0].morphology.get_form(stem_id, slot_id))
        pop.agents[0].morphology.set_form(stem_id, slot_id, changed_form)

        # Force emission of exactly that cell from speaker 0 to all partners
        orig_pm = Agent.produce_messages

        def forced_pm(self: Agent, partners: List[Agent]):
            if self.idx == 0:
                return [
                    (self.idx, p.idx, stem_id, slot_id, changed_form) for p in partners
                ]
            return []

        Agent.produce_messages = forced_pm
        try:
            sim.step(1)
        finally:
            Agent.produce_messages = orig_pm

        for ag in pop.agents[1:]:
            self.assertEqual(ag.morphology.get_form(stem_id, slot_id), changed_form)

    def test_step_inline_adoption_only_touched_listeners(self):
        """Inline mode: only listeners who heard something adopt in the same substep."""
        logging.info("test_step_inline_adoption_only_touched_listeners()")
        sim = self._mk_sim(sched_mode="inline")
        pop = sim.population

        stem_id, slot_id = 1, 2
        changed_form = alt_form(pop.agents[0].morphology.get_form(stem_id, slot_id))
        pop.agents[0].morphology.set_form(stem_id, slot_id, changed_form)

        # Force speaker 0 to send to *only* agent 1 (not agent 2)
        orig_pm = Agent.produce_messages

        def selective_pm(self: Agent, partners: List[Agent]):
            if self.idx == 0 and partners:
                # choose lowest-index non-self partner
                target = sorted(p.idx for p in partners if p.idx != self.idx)[0]
                return [(self.idx, target, stem_id, slot_id, changed_form)]
            return []

        Agent.produce_messages = selective_pm
        try:
            sim.step(1)
        finally:
            Agent.produce_messages = orig_pm

        # Agent 1 should have adopted; agent 2 should remain unchanged.
        self.assertEqual(
            pop.agents[1].morphology.get_form(stem_id, slot_id), changed_form
        )
        self.assertNotEqual(
            pop.agents[2].morphology.get_form(stem_id, slot_id), changed_form
        )

    def test_refine_order_invokes_compression_scheduler_on_selected_agents(self):
        """Agents in refine_order should advance compression schedule; others should not."""
        logging.info("test_refine_order_invokes_compression_scheduler_on_selected_agents()")
        sim = self._mk_sim(sched_mode="barrier", refine_order=[1, 2])
        pop = sim.population

        c0 = pop.agents[0]._compression_tick
        c1 = pop.agents[1]._compression_tick
        c2 = pop.agents[2]._compression_tick

        # Make emission empty to avoid irrelevant adoption noise
        orig_pm = Agent.produce_messages
        Agent.produce_messages = lambda self, partners: []
        try:
            sim.step(1)
        finally:
            Agent.produce_messages = orig_pm

        self.assertEqual(pop.agents[0]._compression_tick, c0)  # not refined
        self.assertEqual(pop.agents[1]._compression_tick, c1 + 1)  # refined
        self.assertEqual(pop.agents[2]._compression_tick, c2 + 1)  # refined

    def test_events_split_then_merge(self):
        """Scheduled split/merge events mutate the network and component labels."""
        logging.info("test_events_split_then_merge()")

        events = {
            1: [
                {
                    "type": "split",
                    "params": {"num_components": 3, "seed": 123, "within_kind": "keep"},
                }
            ],
            2: [{"type": "merge", "params": {"strategy": "chain", "seed": 321}}],
        }
        sim = Simulation(
            iterations=3,
            scheduler_params={"kind": "test", "update_mode": "barrier"},
            events=events,
            collector_params={},
            population_params={
                "num_agents": 12,
                "utterance_length": 1,
                "agent_params": {
                    "adoption_params": {"method": "bernoulli", "p": 0.0},
                    "compression_params": {"method": "drastic", "thresh": 1.0},
                    "contact_policy_params": {"method": "broadcast"},
                },
                "network_params": {
                    "kind": "scale_free",
                    "num_components": 1,
                    "seed": 9,
                },
                "language_params": {},
                "seed": 9,
            },
        )

        # tick 1: split
        sim.step(1)
        self.assertEqual(nx.number_connected_components(sim.population.graph), 3)
        self.assertEqual(len({a.component for a in sim.population.agents}), 3)

        # tick 2: merge
        sim.step(2)
        self.assertEqual(nx.number_connected_components(sim.population.graph), 1)
        self.assertEqual(
            len({a.component for a in sim.population.agents}), 3
        )  # component labels retained

    def test_event_sets_adoption_policy(self):
        """Scheduled adoption_policy events update selected agents only."""
        logging.info("test_event_sets_adoption_policy()")

        events = {
            1: [
                {
                    "type": "adoption_policy",
                    "params": {
                        "method": "bernoulli",
                        "p": 0.25,
                        "novelty": 0.5,
                        "agent_selection": "agents",
                        "selection_params": {"agent_ids": [1]},
                        "seed": 123,
                    },
                }
            ]
        }
        sim = self._mk_sim(events=events)

        sim.step(1)

        for idx, ag in enumerate(sim.population.agents):
            if idx == 1:
                self.assertEqual(
                    ag.adoption_policy.__class__.__name__, "BernoulliAdoption"
                )
                self.assertEqual(ag.adoption_policy.p, 0.25)
                self.assertEqual(ag.adoption_policy.novelty, 0.5)
            else:
                self.assertEqual(ag.adoption_policy.p, 1.0)
                self.assertEqual(ag.adoption_policy.novelty, 0.0)

    def test_ilm_turnover_occurs_on_schedule(self):
        """With ticks_per_generation=1, turnover should replace morphologies each step."""
        logging.info("test_ilm_turnover_occurs_on_schedule()")
        ilm_cfg = {
            "ticks_per_generation": 1,
            "mentorship": {
                "mode": "connected",
                "k": 1,
                "require_anchor": True,
                "seed": 5,
            },
            "network": {"persistence": "persistent"},
        }
        sim = self._mk_sim(n_agents=4, sched_mode="barrier", ilm=ilm_cfg)
        pop = sim.population

        # Learners are built just-in-time at turnover and cleared afterwards.
        self.assertEqual(pop.learners, [])
        morph_ids_before = [id(ag.morphology) for ag in pop.agents]

        # One step should roll generation (ticks_per_generation=1)
        orig_pm = Agent.produce_messages
        Agent.produce_messages = lambda self, partners: []
        try:
            sim.step(1)
        finally:
            Agent.produce_messages = orig_pm
        morph_ids_after = [id(ag.morphology) for ag in pop.agents]
        self.assertNotEqual(morph_ids_before, morph_ids_after)
        self.assertEqual(pop.learners, [])

    def test_run_calls_collector_including_tick_zero_and_finalise(self):
        """run() should report tick 0, then each step, then finalise."""
        logging.info("test_run_calls_collector_including_tick_zero_and_finalise()")
        sim = self._mk_sim(sched_mode="barrier")
        self.assertIsInstance(sim.collector, CollectorStub)

        sim.run()
        # ticks should include 0..iterations
        self.assertEqual(sim.collector.ticks, [0, 1, 2, 3])
        self.assertTrue(sim.collector.finalised)


if __name__ == "__main__":
    absltest.main()
