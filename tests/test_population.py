"""Tests for Population using the real network builder (core.network)."""

from typing import List

import networkx as nx
from absl import logging
from absl.testing import absltest

import core.population as pop_mod
from core.population import Population
from core.agent import Agent
import core.forms.morphology as morph
from core.forms.utils import stem_and_affix, make_form
from core.phonology.phonrules import Cascade
import core.network as net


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
    return make_form(base + "_alt", suf)


# --- minimal patches ONLY for morphology builders (keep real network) ---


def build_morphologies_with_cache_stub(
    *, num_agents, **kwargs
) -> List[morph.Morphology]:
    return [make_small_morph() for _ in range(int(num_agents))]


def make_blank_morphology_like_stub(base: morph.Morphology) -> morph.Morphology:
    # Structural clone; learners will overwrite via the learner policy anyway
    return morph.Morphology.from_serializable(base.to_serializable())


# ----------------- tests -----------------


class PopulationRealNetworkTester(absltest.TestCase):

    def setUp(self):
        super().setUp()
        # Patch ONLY the population_utils functions; keep the real core.network.
        self._p1 = pop_mod.util_build_morphologies_with_cache
        self._p2 = pop_mod.util_make_blank_morphology_like
        pop_mod.util_build_morphologies_with_cache = build_morphologies_with_cache_stub
        pop_mod.util_make_blank_morphology_like = make_blank_morphology_like_stub

    def tearDown(self):
        pop_mod.util_build_morphologies_with_cache = self._p1
        pop_mod.util_make_blank_morphology_like = self._p2
        super().tearDown()

    def test_init_uses_real_network_builder(self):
        logging.info("test_init_uses_real_network_builder()")
        pop = Population(
            num_agents=8,
            utterance_length=3,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            # Real builder: BA graph (m=1 default) → tree with n-1 edges
            network_params={"kind": "scale_free", "seed": 123, "num_components": 1},
            language_params={},
            seed=42,
        )
        self.assertEqual(len(pop), 8)
        self.assertEqual(nx.number_connected_components(pop.graph), 1)
        self.assertEqual(pop.num_edges(), 7)  # BA(n, m=1) has n-1 edges
        # Neighbors reflect graph degrees (two leaves have degree 1 in a tree)
        degs = [len(a.other_agents) for a in pop.agents]
        self.assertGreaterEqual(degs.count(1), 2)
        self.assertIn("8 agents", repr(pop))

    def test_multiple_components_and_labels(self):
        logging.info("test_multiple_components_and_labels()")
        pop = Population(
            num_agents=10,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            # Build two disjoint ER components with fixed seed
            network_params={
                "kind": "erdos_renyi",
                "seed": 5,
                "num_components": 2,
                "kind_params": {"p": 0.4},
            },
            language_params={},
            seed=7,
        )
        self.assertEqual(nx.number_connected_components(pop.graph), 2)
        # component_id attribute must exist for all nodes
        attrs = nx.get_node_attributes(pop.graph, "component_id")
        self.assertEqual(set(attrs.keys()), set(pop.graph.nodes()))
        # Agents carry component labels consistent with node attrs
        comp_map = net.node_to_component(pop.graph)
        for ag in pop.agents:
            self.assertEqual(ag.component, comp_map[ag.idx])

    def test_build_learners_and_copy_mentor(self):
        logging.info("test_build_learners_and_copy_mentor()")
        pop = Population(
            num_agents=4,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 1, "num_components": 1},
            language_params={},
            seed=1,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        # mutate mentor[0]
        si, ai = 0, 1
        before = pop.agents[0].morphology.get_form(si, ai)
        pop.agents[0].morphology.set_form(si, ai, alt_form(before))
        # build learners and verify copy
        pop.build_learners(
            adoption_params={"method": "bernoulli", "p": 0.0},
            compression_params={"method": "drastic", "thresh": 1.0},
        )
        self.assertEqual(len(pop.learners), len(pop.agents))
        self.assertEqual(
            pop.learners[0].morphology.get_form(si, ai),
            pop.agents[0].morphology.get_form(si, ai),
        )

    def test_assign_mentors_modes_connected_random_one_to_one(self):
        logging.info("test_assign_mentors_modes_connected_random_one_to_one()")
        pop = Population(
            num_agents=9,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "scale_free", "seed": 3, "num_components": 3},
            language_params={},
            seed=11,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        pop.build_learners(
            adoption_params={"method": "bernoulli", "p": 0.0},
            compression_params={"method": "drastic", "thresh": 1.0},
        )
        comp_map = net.node_to_component(pop.graph)

        # connected: mentors drawn from neighbors within component
        pop.assign_mentors(mode="connected", k=2, require_anchor=True, seed=7)
        for lid, mentors in pop.mentor_map.items():
            anchor = lid % len(pop.agents)
            for m in mentors:
                self.assertEqual(comp_map[m], comp_map[anchor])

        # random: uniform within component (by implementation)
        pop.assign_mentors(mode="random", k=3, require_anchor=True, seed=9)
        for lid, mentors in pop.mentor_map.items():
            anchor = lid % len(pop.agents)
            for m in mentors:
                self.assertEqual(comp_map[m], comp_map[anchor])

        # one_to_one: exactly the anchor
        pop.assign_mentors(mode="one_to_one", k=1)
        for lid, mentors in pop.mentor_map.items():
            self.assertEqual(mentors, [lid])  # one_to_one: learner i gets agent i

    def test_assign_mentors_max_path_distance(self):
        """max_path_distance zeroes donor weights beyond that path distance."""
        logging.info("test_assign_mentors_max_path_distance()")
        # Line graph 0--1--2--3: anchor 0, max_path_distance=1 -> only 0,1 keep donor weight.
        pop = Population(
            num_agents=4,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 1, "num_components": 1},
            language_params={},
            seed=1,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        # Build a line graph manually for predictable distances
        pop.graph.clear_edges()
        pop.graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
        pop._sync_agents_with_graph(pop.agents, pop.graph)
        pop.recompute_components()
        pop.assign_mentors(n=4, mode="random", k=4, require_anchor=True, seed=7)
        pop.assign_mentors(n=4, mode="random", k=4, require_anchor=True, seed=7, max_path_distance=1)
        mentors = pop.mentor_map[0]
        weights = pop.mentor_weight_map[0]
        self.assertEqual(len(mentors), 4)
        self.assertEqual(len(weights), len(mentors))
        by_mentor = {m: w for m, w in zip(mentors, weights)}
        self.assertGreater(by_mentor.get(0, 0.0), 0.0)
        self.assertGreater(by_mentor.get(1, 0.0), 0.0)
        self.assertEqual(by_mentor.get(2, 0.0), 0.0)
        self.assertEqual(by_mentor.get(3, 0.0), 0.0)

    def test_assign_mentors_random_mode(self):
        """random selects k agents (anchor + k-1 random) from component."""
        logging.info("test_assign_mentors_random_mode()")
        pop = Population(
            num_agents=6,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 1, "num_components": 1},
            language_params={},
            seed=1,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        pop.build_learners(
            adoption_params={"method": "bernoulli", "p": 0.0},
            compression_params={"method": "drastic", "thresh": 1.0},
        )
        # Anchor universal: learner i replaces agent i; k mentors from component
        pop.assign_mentors(mode="random", k=3, seed=42)
        for lid, mentors in pop.mentor_map.items():
            self.assertEqual(len(mentors), 3)
            self.assertIn(lid, mentors)  # anchor (lid) always included
            for m in mentors:
                self.assertIn(m, range(len(pop.agents)))
        pop.assign_mentors(mode="random", k=2, seed=43)
        for lid, mentors in pop.mentor_map.items():
            self.assertEqual(len(mentors), 2)
            self.assertIn(lid, mentors)
            for m in mentors:
                self.assertIn(m, range(len(pop.agents)))

    def test_assign_mentors_distance_suppression_linear(self):
        """distance_suppression=linear weights mentors by 1/(1+decay*d)."""
        logging.info("test_assign_mentors_distance_suppression_linear()")
        pop = Population(
            num_agents=4,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 1, "num_components": 1},
            language_params={},
            seed=1,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        pop.graph.clear_edges()
        pop.graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
        pop._sync_agents_with_graph(pop.agents, pop.graph)
        pop.recompute_components()
        pop.assign_mentors(
            n=4, mode="random", k=3, seed=99,
            distance_suppression="linear", distance_decay=2.0,
        )
        # Should have mentors; anchor required when using suppression
        for lid in range(4):
            self.assertIn(lid, pop.mentor_map)
            self.assertIn(lid, pop.mentor_map[lid])  # anchor (lid) always present

    def test_assign_mentors_suppression_respects_connected_mode_pool(self):
        """Suppression should only reweight/filter the mode-defined candidate pool."""
        logging.info("test_assign_mentors_suppression_respects_connected_mode_pool()")
        pop = Population(
            num_agents=4,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 1, "num_components": 1},
            language_params={},
            seed=1,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        # Line graph 0--1--2--3 gives predictable connected-mode pools.
        pop.graph.clear_edges()
        pop.graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
        pop._sync_agents_with_graph(pop.agents, pop.graph)
        pop.recompute_components()

        pop.assign_mentors(
            n=4,
            mode="connected",
            k=3,
            seed=31,
            distance_suppression="linear",
            distance_decay=1.0,
        )
        for lid, mentors in pop.mentor_map.items():
            allowed = {lid} | set(net.neighbors_within_component(pop.graph, lid))
            self.assertTrue(set(mentors).issubset(allowed))

    def test_cutoff_suppression_applies_at_mixing_time(self):
        """Cutoff suppression can keep mentor list broad but force donor choice to anchor."""
        logging.info("test_cutoff_suppression_applies_at_mixing_time()")
        pop = Population(
            num_agents=4,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 1, "num_components": 1},
            language_params={},
            seed=1,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1, "mix": "per_form"}},
        )
        base = pop.agents[0].morphology
        for aid, ag in enumerate(pop.agents):
            for si, stem in enumerate(base.stem_list):
                for ai in range(len(base.affix_list)):
                    ag.morphology.set_form(si, ai, f"{stem}_M{aid}_{ai}")

        pop.assign_mentors(
            n=4,
            mode="random",
            k=4,
            seed=7,
            max_path_distance=0,
        )
        for lid in range(4):
            self.assertEqual(len(pop.mentor_map[lid]), 4)
            self.assertEqual(len(pop.mentor_weight_map[lid]), 4)

        pop.build_learners(
            adoption_params={"method": "bernoulli", "p": 0.0},
            compression_params={"method": "drastic", "thresh": 1.0},
        )

        for lid, lr in enumerate(pop.learners):
            for si in range(len(base.stem_list)):
                for ai in range(len(base.affix_list)):
                    self.assertEqual(
                        lr.morphology.get_form(si, ai),
                        pop.agents[lid].morphology.get_form(si, ai),
                    )

    def test_assign_mentors_distance_suppression_distinct_k(self):
        """Suppressed mentor sampling should return distinct mentors up to k."""
        logging.info("test_assign_mentors_distance_suppression_distinct_k()")
        pop = Population(
            num_agents=6,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 1, "num_components": 1},
            language_params={},
            seed=1,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        pop.assign_mentors(
            n=6,
            mode="random",
            k=4,
            seed=123,
            distance_suppression="exponential",
            distance_decay=1.0,
        )
        for lid, mentors in pop.mentor_map.items():
            self.assertEqual(len(mentors), 4)
            self.assertEqual(len(set(mentors)), 4)
            self.assertIn(lid, mentors)

    def test_turnover_persistent_and_nonpersistent(self):
        logging.info("test_turnover_persistent_and_nonpersistent()")
        # Persistent
        pop = Population(
            num_agents=4,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "complete", "seed": 0, "num_components": 1},
            language_params={},
            seed=99,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        pop.build_learners(
            adoption_params={"method": "bernoulli", "p": 0.0},
            compression_params={"method": "drastic", "thresh": 1.0},
        )
        si, ai = 1, 1
        before = pop.agents[1].morphology.get_form(si, ai)
        pop.learners[1].morphology.set_form(si, ai, alt_form(before))
        pop.assign_mentors(mode="one_to_one", k=1)
        pop.turnover(persistence="persistent")
        self.assertEqual(pop.agents[1].morphology.get_form(si, ai), alt_form(before))
        self.assertEqual(pop.learners, [])

        # Nonpersistent (rebuild within components; real function preserves component count)
        pop2 = Population(
            num_agents=6,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "scale_free", "seed": 3, "num_components": 2},
            language_params={},
            seed=7,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )
        pop2.build_learners(
            adoption_params={"method": "bernoulli", "p": 0.0},
            compression_params={"method": "drastic", "thresh": 1.0},
        )
        before_comps = nx.number_connected_components(pop2.graph)
        pop2.turnover(persistence="nonpersistent", rebuild_type="erdos_renyi", seed=13)
        after_comps = nx.number_connected_components(pop2.graph)
        self.assertEqual(before_comps, after_comps)
        self.assertEqual(pop2.learners, [])

    def test_turnover_nonpersistent_respects_component_ids(self):
        """Non-persistent turnover rebuilds within component_id groups."""
        logging.info("test_turnover_nonpersistent_respects_component_ids()")
        pop = Population(
            num_agents=8,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "scale_free", "seed": 3, "num_components": 2},
            language_params={},
            seed=7,
            ilm_params={"mentorship": {"mode": "one_to_one", "k": 1}},
        )

        pop.merge(strategy="chain", seed=41)
        self.assertEqual(nx.number_connected_components(pop.graph), 1)
        self.assertEqual(
            len(set(nx.get_node_attributes(pop.graph, "component_id").values())),
            2,
        )

        pop.build_learners(
            adoption_params={"method": "bernoulli", "p": 0.0},
            compression_params={"method": "drastic", "thresh": 1.0},
        )
        pop.turnover(persistence="nonpersistent", rebuild_type="erdos_renyi", seed=13)

        self.assertEqual(nx.number_connected_components(pop.graph), 2)
        for nodes in nx.connected_components(pop.graph):
            cids = {pop.graph.nodes[n]["component_id"] for n in nodes}
            self.assertEqual(len(cids), 1)

    def test_split_and_merge_real_network(self):
        logging.info("test_split_and_merge_real_network()")
        pop = Population(
            num_agents=12,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "scale_free", "seed": 10, "num_components": 1},
            language_params={},
            seed=10,
        )
        # Split into 3 components; keep intra-group edges; seed for determinism
        pop.split(num_components=3, seed=555, within_kind="keep")
        self.assertEqual(nx.number_connected_components(pop.graph), 3)
        comps_after_split = {a.component for a in pop.agents}
        self.assertEqual(len(comps_after_split), 3)

        # Merge all components with a deterministic strategy
        pop.merge(strategy="chain", seed=777)
        self.assertEqual(nx.number_connected_components(pop.graph), 1)
        comps_after_merge = {a.component for a in pop.agents}
        # recompute_components() is called in merge(); labels should be retained
        self.assertEqual(len(comps_after_merge), 3)

    def test_compute_system_rewards_presence_and_bounds(self):
        logging.info("test_compute_system_rewards_presence_and_bounds()")
        pop = Population(
            num_agents=7,
            utterance_length=3,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={
                "kind": "log_normal",
                "seed": 12,
                "num_components": 2,
                "kind_params": {"mu": 1.0, "sigma": 1.0},
            },
            language_params={},
            seed=12,
        )
        rewards = pop.compute_system_rewards()
        # Presence
        must_keys = [
            "paradigms",
            "stem_alternate_patterns",
            "phonetic_non_confusability",
            "stem_alternation_entropy",
            "complexity",
            "transfers",
            "clashing_forms",
            "stem_alternation_entropy_population",
            "complexity_population",
            "num_components",
            "largest_component_fraction",
            "component_size_entropy",
            "total",
        ]
        for k in must_keys:
            self.assertIn(k, rewards)
            self.assertIsInstance(rewards[k], (int, float))

        # Basic sanity bounds
        self.assertGreaterEqual(rewards["largest_component_fraction"], 0.0)
        self.assertLessEqual(rewards["largest_component_fraction"], 1.0)
        self.assertGreaterEqual(rewards["num_components"], 1.0)
        # 'total' should be finite (not NaN)
        self.assertTrue(rewards["total"] == rewards["total"])

    def test_degree_selection_within_component(self):
        logging.info("test_degree_selection_within_component()")
        pop = Population(
            num_agents=12,
            utterance_length=2,
            agent_params={
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 1.0},
                "contact_policy_params": {"method": "broadcast"},
            },
            network_params={"kind": "scale_free", "seed": 21, "num_components": 2},
            language_params={},
            seed=21,
        )
        comp_map = pop._component_map()
        target_component = sorted(comp_map.keys())[0]
        agents_in_component = list(comp_map[target_component])
        self.assertGreaterEqual(len(agents_in_component), 2)

        selected = pop._select_agents(
            "degree_high",
            {"fraction": 0.5, "component_id": target_component},
            seed=123,
        )

        # Ensure selection is constrained to the requested component.
        self.assertTrue(set(selected).issubset(set(agents_in_component)))

        # Ensure ranking is degree-based within that component only.
        ranked = sorted(
            [(i, int(pop.graph.degree(i))) for i in agents_in_component],
            key=lambda x: x[1],
            reverse=True,
        )
        expected_n = max(1, int(round(0.5 * len(agents_in_component))))
        expected = [i for i, _ in ranked[:expected_n]]
        self.assertEqual(selected, expected)


if __name__ == "__main__":
    absltest.main()
