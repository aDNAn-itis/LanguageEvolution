import random
from typing import List, Optional, Sequence, Dict
import math
from collections import defaultdict

import networkx as nx

import core.network as net
import core.phonology.phonrules as phonrules
from core.lexicon.lexicon import gen_relative_frequencies
from core.forms.morphology import Morphology
from core.forms.utils import make_form
from core.agent import Agent
from core.lexicon.lexicon import Lexicon
from core.lexicon.templates import TEMPLATES
from core.phonology.phonrules import RULES
import core.phonology.rule_library as rl
import random
from core.ilm import make_learner
from core.semantics import attach_semantics_to_population


class Population:
    """Manages a cohort of agents and their social network over generations.

    Population is responsible for constructing agents and their initial
    interactions, orchestrating intergenerational learning (ILM), and computing
    population-wide metrics. It owns the social graph, maintains component
    assignments, and provides split/merge operations to alter network structure
    during a simulation.

    Parameters
    ----------
    num_agents : int
        Number of adult agents (graph nodes) in the population.
    utterance_length : int
        Number of forms produced per utterance by an agent.
    agent_params : dict
        Parameters forwarded to ``core.agent.Agent`` construction (e.g., adoption
        and lexicon update policies for adults).
    network_params : dict
        Graph configuration passed to network construction utilities
        (e.g., kind, density, preferential attachment settings).
    language_params : dict
        Lexicon and phonology configuration for creating each agent's
        ``core.forms.morphology.Morphology``. Includes stems, affixes, phonology
        rules, and dialect controls (e.g., number of dialects, differences).
    seed : int
        Random seed for reproducible agent construction and dialect sampling.
    **kwargs
        Optional keyword arguments. Recognized key: ``ilm_params`` grouping
        learner cohort and mentorship/network turnover parameters.

    Attributes
    ----------
    agents : List[core.agent.Agent]
        Adult agents that occupy graph nodes.
    graph : networkx.Graph
        The social network connecting adult agents.
    ilm_params : dict | None
        Intergenerational learning configuration if provided.
    learners : List[core.agent.Agent]
        Off-graph learner cohort created during ILM phases.
    mentor_map : Dict[int, List[int]]
        Maps learner index to a list of adult mentor indices.
    anchor_map : Dict[int, int]
        Maps learner index to its anchoring adult (used in persistent turnover).

    Behavior
    --------
    - ``build_learners(adoption_params, lexupd_params)``: creates learners with
      blank morphologies structurally matching their anchors.
    - ``assign_mentors(mode, k, require_anchor, seed)``: assigns mentors per
      learner constrained by connected components; modes include ``connected``,
      ``random``, and ``one_to_one``.
    - ``deliver_to_learners(utterances)``: mentors produce samples; learners hear,
      adopt, and extend their morphologies.
    - ``turnover(persistence, rebuild_type, seed)``: replaces adults with learners
      (anchored when persistent). In non-persistent mode, rewires edges within
      existing components and recomputes component labels.
    - ``split(num_components, ...)`` / ``merge(...)``: mutate the social graph,
      resynchronize agent connections, and recompute components.
    - ``recompute_components()``: sets ``Agent.component`` from explicit node
      attribute if present, else from connected components.
    - ``compute_system_rewards()``: returns population-wide metrics including
      clashing forms, stem alternation entropy, complexity, component statistics,
      and a ``total`` convenience sum.

    Notes
    -----
    - Side effects: methods mutate agent morphologies, the social graph, and
      component labels. Learner management clears internal buffers after turnover.
    - Determinism: with fixed ``seed`` and consistent parameters, construction and
      mentor sampling are reproducible; stochastic network rebuilds accept a seed.
    """

    def __init__(
        self,
        num_agents: int,
        utterance_length: int,
        agent_params: dict,
        network_params: dict,
        language_params: dict,
        seed: int,
        **kwargs,
    ) -> None:
        self.num_agents = num_agents
        self.utterance_length = utterance_length
        self.agent_params = agent_params
        self.network_params = network_params
        self.agents = self._build_agents(
            num_agents=num_agents,
            utterance_length=utterance_length,
            agent_params=agent_params,
            language_params=language_params,
            rng=random.Random(seed),
        )
        self.ilm_params = kwargs.get("ilm_params", None)
        self.semantics_params = kwargs.get("semantics_params", None)
        # Initialize learner (defaults to base copy-parent behavior)
        if self.ilm_params:
            self.learner = make_learner(self.ilm_params.get("learner", {}))
        else:
            self.learner = None
        self.graph = net.build_graph(num_agents, network_params)
        self._sync_agents_with_graph(self.agents, self.graph)
        self.recompute_components()
        self.learners = []
        self.mentor_map = {}
        self.anchor_map = {}

        # Optional semantics: attach a shared space if provided
        if self.semantics_params:
            dim = int(self.semantics_params.get("dim", 8))
            seed_val = self.semantics_params.get("seed", None)
            attach_semantics_to_population(self, dim=dim, seed=seed_val)

    def _build_agents(
        self,
        num_agents: int,
        utterance_length: int,
        agent_params: dict,
        language_params: dict,
        rng: random.Random,
    ) -> List[Agent]:

        stems, affixes, rule_bundles, affix_list = _make_lexicon_params(
            num_agents, language_params
        )

        # global pools
        stem_pool = stems.random(language_params["stems"]["count"])
        base_affixes = (
            list(affix_list)
            if affix_list is not None
            else affixes.random(language_params["affixes"]["count"])
        )

        per_agent_affixes = _maybe_split_affixes(
            base_affixes, num_agents, language_params
        )

        cascades = _make_cascades(rule_bundles, language_params["dialects"])

        dial_stems, dial_affixes = _make_dialects(
            stems,
            affixes,
            stem_pool,
            base_affixes,
            language_params.get("dialects", 1),
            language_params.get("dialect_different_stems", 0),
            language_params.get("dialect_different_affixes", 0),
            rng,
        )

        agents: List[Agent] = []
        for idx in range(num_agents):
            d_idx = (
                idx
                if language_params.get("agent_is_dialect", False)
                else rng.randrange(language_params.get("dialects", 1))
            )
            affs = per_agent_affixes[idx] if per_agent_affixes else dial_affixes[d_idx]
            morph = Morphology(
                stem_list=dial_stems[d_idx],
                affix_list=affs,
                cascade=cascades[d_idx],
                slot_frequencies=gen_relative_frequencies(affs),
            )
            agent = Agent(
                idx=idx,
                morphology=morph,
                utterance_length=utterance_length,
                **agent_params,
            )
            agents.append(agent)
        return agents

    def _sync_agents_with_graph(self, agents: List[Agent], graph: nx.Graph) -> None:
        # Build bidirectional connections from graph edges
        # Clear existing connections
        for ag in agents:
            ag.other_agents = []
        for i in graph.nodes():
            for j in graph.neighbors(i):
                if j > i:
                    agents[i].connect(agents[j])

    def _update_agent_connections(self) -> None:
        # wipe the agent neighbor lists
        for ag in self.agents:
            ag.other_agents = []
        self._sync_agents_with_graph(self.agents, self.graph)

    def __len__(self) -> int:
        return len(self.agents)

    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    def __repr__(self) -> str:
        return f"<Population | {len(self)} agents, {self.num_edges()} edges>"

    def build_learners(
        self,
        adoption_params: dict,
        lexupd_params: dict,
    ) -> None:
        """Instantiate a cohort of learners (off-graph) with blank morphologies.

        Defaults: num_learners == number of adults; policies fall back to adults'.
        """
        n = self.num_agents
        self.learners = []
        for i in range(n):
            # Anchor adult by index if sizes match; else wrap-around
            adult = self.agents[i % len(self.agents)]
            m_blank = _make_blank_morphology_like(adult.morphology)
            learner = Agent(
                idx=len(self.agents) + i,  # off-graph index space
                morphology=m_blank,
                utterance_length=self.utterance_length,
                adoption_params=adoption_params,
                lexicon_update_params=lexupd_params,
            )
            # Apply learner function: by default copies parent's morphology
            self.learner(parent=adult, child=learner)
            self.learners.append(learner)
        # reset mentor/anchor maps
        self.mentor_map = {}
        self.anchor_map = {}

    def _component_map(self) -> Dict[int, List[int]]:
        comps: Dict[int, List[int]] = {}
        for n, data in self.graph.nodes(data=True):
            cid = data.get("component_id")
            if isinstance(cid, int):
                comps.setdefault(cid, []).append(n)
        if not comps:
            for cid, nodes in enumerate(nx.connected_components(self.graph)):
                comps[cid] = sorted(list(nodes))
        else:
            for k in list(comps.keys()):
                comps[k] = sorted(comps[k])
        return comps

    def assign_mentors(
        self,
        mode: str = "one_to_one",
        k: int = 1,
        require_anchor: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        """Assign mentors for each learner, constrained within components.

        mode: "connected" | "random" | "one_to_one"
        """
        if not self.learners:
            return
        mode = str(mode).lower()
        k = max(1, int(k))
        rng = random.Random(seed)
        comps = net.component_nodes(self.graph)
        adult_to_comp = net.node_to_component(self.graph)
        self.mentor_map = {}
        self.anchor_map = {}
        for i, _ in enumerate(self.learners):
            anchor = i % len(self.agents)
            mentors = []
            # assigning a specific agent index to the learner
            if require_anchor:
                mentors.append(anchor)
                self.anchor_map[i] = anchor
            comp_id = adult_to_comp.get(anchor, 0)
            comp_nodes = comps.get(comp_id, [anchor])
            if k > len(mentors):
                need = k - len(mentors)
                if mode == "connected":
                    nbrs = net.neighbors_within_component(self.graph, anchor)
                    rng.shuffle(nbrs)
                    extra = nbrs[:need]
                elif mode == "random":
                    pool = [n for n in comp_nodes if n != anchor and n not in mentors]
                    rng.shuffle(pool)
                    extra = pool[:need]
                else:
                    extra = []
                mentors.extend(extra)
            mentors = list(dict.fromkeys(mentors))
            if not mentors:
                mentors = [anchor]
            self.mentor_map[i] = mentors

    def add_learners(self) -> None:
        learner_params = self.ilm_params["learners"]
        self.build_learners(
            adoption_params=learner_params["adoption_policy"],
            lexupd_params=learner_params["lexicon_update"],
        )
        self.assign_mentors(**self.ilm_params["mentorship"])
        # Ensure learners receive semantics if enabled
        if getattr(self, "semantics_params", None):
            dim = int(self.semantics_params.get("dim", 8))
            seed_val = self.semantics_params.get("seed", None)
            attach_semantics_to_population(self, dim=dim, seed=seed_val)

    def generation_turnover(self) -> None:
        self.turnover(**self.ilm_params["network"])
        self.add_learners()

    def deliver_to_learners(self, utterances: int) -> None:
        for i, learner in enumerate(self.learners):
            mentors = self.mentor_map.get(i, [i % len(self.agents)])
            for midx in mentors:
                speaker = self.agents[midx]
                samples = speaker.morphology.random_generation(utterances)
                for stem_idx, aff_idx, form in samples:
                    learner.hear(
                        speaker=speaker,
                        stem_index=int(stem_idx),
                        affix_index=int(aff_idx),
                        form=str(form),
                    )
            learner.adopt_from_buffer()
            learner.extend_morphology()

    def turnover(
        self,
        persistence: str = "persistent",
        rebuild_type: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        if str(persistence).lower() == "persistent":
            # Replace adult morphologies at anchor positions if available; else by index
            for i, lr in enumerate(self.learners):
                tgt = self.anchor_map.get(i, i % len(self.agents))
                self.agents[tgt].morphology = lr.morphology
        else:
            # Replace adults by index, then rewire within each existing component
            for i, lr in enumerate(self.learners):
                if i < len(self.agents):
                    self.agents[i].morphology = lr.morphology
            # Rebuild edges per current connected component to preserve component count/IDs
            kind = str(rebuild_type or self.network_params.get("kind", "scale_free"))
            self.graph = net.rebuild_within_components(
                self.graph,
                kind=kind,
                seed=seed,
            )
            self._sync_agents_with_graph(self.agents, self.graph)
            self.recompute_components()
        # Clear learners for next generation
        self.learners = []
        self.mentor_map = {}
        self.anchor_map = {}

    def split(self, num_components: int, **kwargs) -> None:
        print(f"\tsplitting into {num_components} components")
        self.graph = net.split(self.graph, num_components, **kwargs)
        self._sync_agents_with_graph(self.agents, self.graph)
        self.recompute_components()

    def merge(self, **kwargs) -> None:
        print(f"\tmerging components")
        self.graph = net.merge(self.graph, **kwargs)
        self._sync_agents_with_graph(self.agents, self.graph)
        self.recompute_components()

    def recompute_components(self) -> None:
        """Update `Agent.component` labels from graph node attribute if present,
        otherwise from connected components."""
        # Prefer explicit node attribute 'component_id'
        comp_attr = nx.get_node_attributes(self.graph, "component_id")
        if comp_attr:
            for ag in self.agents:
                ag.component = int(comp_attr.get(ag.idx, 0))
            return
        # Fallback: derive from connected components
        comp_map = {}
        for comp_id, nodes in enumerate(nx.connected_components(self.graph)):
            for node in nodes:
                comp_map[node] = comp_id
        for ag in self.agents:
            ag.component = comp_map.get(ag.idx, 0)

    def compute_system_rewards(self) -> Dict[str, float]:
        """Computes the system rewards.

        From the morphologies:
        - Number of paradigms.
        - Number of stem alternate patterns.
        - Phonetic distance between forms.
        - Articulatory ease.

        For the population
        - To what extent agents agree on forms.

        Returns:
        A dictionary with the reward components.
        """
        reward = defaultdict(float)
        # Aggregate per-agent rewards
        for agent in self.agents:
            agent_reward = agent.compute_morphology_statistics()
            for k, v in agent_reward.items():
                reward[k] += v
            # average
            for k in agent_reward.keys():
                agent_reward[k] = agent_reward[k] / len(self.agents)

        # Pairwise disagreement across agents' forms
        disagr = 0
        num_agents = len(self.agents)
        for i in range(num_agents - 1):
            i_forms = self.agents[i].morphology.all_forms()
            for j in range(i + 1, num_agents):
                j_forms = self.agents[j].morphology.all_forms()
                for f1, f2 in zip(i_forms, j_forms):
                    disagr += 0 if f1 == f2 else 1

        reward["clashing_forms"] = disagr

        # Global stem-alternation metrics across all agents
        all_signatures = []
        for agent in self.agents:
            all_signatures.extend(agent.morphology.all_signatures())

        if all_signatures:
            # Entropy over signature distribution (unweighted counts across lexemes)
            sig_counts: Dict[tuple, int] = defaultdict(int)
            for sig in all_signatures:
                sig_counts[tuple(sig)] += 1
            total = sum(sig_counts.values())
            if total > 0:
                probs = [c / total for c in sig_counts.values()]
                reward["stem_alternation_entropy_population"] = -sum(
                    p * math.log(p, 2) for p in probs if p > 0
                )
            else:
                reward["stem_alternation_entropy_population"] = 0.0

            # Complexity: average number of unique indices per lexeme signature
            complexities = [len(set(sig)) for sig in all_signatures]
            reward["complexity_population"] = sum(complexities) / len(complexities)
        else:
            reward["stem_alternation_entropy_population"] = 0.0
            reward["complexity_population"] = 0.0
        # Components (useful when we allow splits); larger is more fragmented
        num_components = nx.number_connected_components(self.graph)
        reward["num_components"] = float(num_components)
        # Component size statistics
        comp_sizes = (
            [len(c) for c in nx.connected_components(self.graph)]
            if num_components > 0
            else [len(self.agents)]
        )
        total_agents = max(1, len(self.agents))
        largest = max(comp_sizes) if comp_sizes else total_agents
        largest_frac = float(largest) / float(total_agents)
        reward["largest_component_fraction"] = largest_frac
        # Entropy of component-size distribution
        probs = [float(sz) / float(total_agents) for sz in comp_sizes if sz > 0]
        if probs:
            reward["component_size_entropy"] = -sum(
                p * math.log(p, 2) for p in probs if p > 0
            )
        else:
            reward["component_size_entropy"] = 0.0
        reward["total"] = sum(reward.values())
        return reward


def _make_lexicon_params(num_agents: int, language_params: dict):
    stems = Lexicon(
        template=TEMPLATES[language_params["stems"]["template"]],
        other_templates=[
            TEMPLATES[t] for t in language_params["stems"]["other_templates"]
        ],
    )
    affixes = Lexicon(
        template=TEMPLATES[language_params["affixes"]["template"]],
        length_balance=True,
    )

    base_alist = language_params["affixes"].get("explicit_list", None)
    affix_list = base_alist * num_agents if base_alist else None

    if language_params["phonology"]["rules"]:
        rule_list = [
            RULES[rule_name] for rule_name in language_params["phonology"]["rules"]
        ]
        rule_bundles = [rule_list]
    else:
        rule_bundles = [
            rl.CONSERVATIVE_1,
            rl.CONSERVATIVE_2,
            rl.RADICAL_1,
            rl.RADICAL_2,
            rl.FRONTING_APOCOPE_FORTITION,
        ]

    return stems, affixes, rule_bundles, affix_list


def _maybe_split_affixes(
    base_affixes: List[str],
    num_agents: int,
    language_params: dict,
) -> Optional[List[List[str]]]:
    split_affix_list_among_agents = language_params["affixes"].get(
        "split_among_agents", None
    )
    if not split_affix_list_among_agents:
        return None
    if len(base_affixes) % num_agents != 0:
        raise ValueError("Affix list must divide evenly among agents.")
    chunk = len(base_affixes) // num_agents
    return [base_affixes[i * chunk : (i + 1) * chunk] for i in range(num_agents)]


def _make_cascades(
    bundles: Sequence[Sequence[phonrules.Rule]],
    num_dialects: int,
) -> List[phonrules.Cascade]:
    if not bundles:
        raise ValueError("`rule_bundles` cannot be empty.")
    while len(bundles) < num_dialects:
        bundles = list(bundles) + [bundles[-1]]
    return [phonrules.Cascade(*b) for b in bundles[:num_dialects]]


def _make_dialects(
    stems_lex: Lexicon,
    affixes_lex: Lexicon,
    base_stems: List[str],
    base_affixes: List[str],
    num_dialects: int,
    diff_stems: int,
    diff_affixes: int,
    rng: random.Random,
) -> tuple[List[List[str]], List[List[str]]]:
    dial_stems: List[List[str]] = []
    dial_affixes: List[List[str]] = []

    # Build stems per dialect: draw replacements from the broader lexicon and
    # enforce uniqueness.
    for _ in range(num_dialects):
        if diff_stems <= 0:
            dial_stems.append(list(base_stems))
        else:
            new_stems = list(base_stems)
            stem_indices = list(range(len(base_stems)))
            updated_stems = stems_lex.random(diff_stems)
            for stem in updated_stems:
                if stem in new_stems:
                    # Skip adding duplicate stems
                    continue
                idx = rng.choice(stem_indices)
                new_stems[idx] = stem
            dial_stems.append(new_stems)

    # Build affixes per dialect: draw replacements from the broader lexicon.
    # Do not enforce uniqueness.
    for _ in range(num_dialects):
        if diff_affixes <= 0:
            dial_affixes.append(list(base_affixes))
        else:
            new_affixes = list(base_affixes)
            affix_indices = list(range(len(base_affixes)))
            updated_affixes = affixes_lex.random(diff_affixes)
            for affix in updated_affixes:
                idx = rng.choice(affix_indices)
                new_affixes[idx] = affix
            dial_affixes.append(new_affixes)

    return dial_stems, dial_affixes


def _make_blank_morphology_like(src: Morphology) -> Morphology:
    m = Morphology(
        stem_list=list(src.stem_list),
        affix_list=list(src.affix_list),
        cascade=src.cascade,
        slot_frequencies=list(src.slot_probabilities),
    )
    # Set all forms to empty variants preserving structure
    for stem in m.stem_list:
        wf = m.word_forms[stem]
        new_forms = [make_form("", "") for _ in range(len(wf.forms))]
        wf.set_forms(new_forms, reset_signature=True)
    m._compute_signatures_and_paradigms()
    m.transfers = [0] * len(m.stem_list)
    m.stem_changes = [False] * len(m.stem_list)
    return m
