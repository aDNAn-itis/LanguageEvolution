import math
import random
from typing import Dict, List, Optional
from collections import defaultdict

import networkx as nx

import core.network as net
from core.agent import Agent
from core.ilm import make_learner
from core.semantics import attach_semantics_to_population
from core.population_utils import (
    make_blank_morphology_like as util_make_blank_morphology_like,
    build_morphologies_with_cache as util_build_morphologies_with_cache,
)
from core.utils import load_component as load_comp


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
        Number of mentor agents (graph nodes) in the population.
    utterance_length : int
        Number of forms produced per utterance by an agent.
    agent_params : dict
        Parameters forwarded to ``core.agent.Agent`` construction (e.g., adoption
        and compression policies for mentors).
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
        Mentor agents that occupy graph nodes.
    graph : networkx.Graph
        The social network connecting mentor agents.
    ilm_params : dict | None
        Intergenerational learning configuration if provided.
    learners : List[core.agent.Agent]
        Off-graph learner cohort created during ILM phases.
    mentor_map : Dict[int, List[int]]
        Maps learner index to a list of mentor agent indices.
    mentor_weight_map : Dict[int, List[float]]
        Maps learner index to donor-sampling weights aligned to mentor_map.
        Used by learner morphology mixing (per_form / per_paradigm).
    anchor_map : Dict[int, int]
        Maps learner index to its anchoring mentor (used in persistent turnover).

    Behavior
    --------
    - ``build_learners(...)``: creates learners with morphologies built from the
      mentor list (1 mentor → copy, N>1 → mix). No learner-mentor communication;
      morphology is set at instantiation only.
    - ``assign_mentors(mode, k, require_anchor, seed, max_path_distance,
      distance_suppression, distance_decay)``: assigns mentors per learner.
      Modes: ``connected``, ``random``, ``one_to_one``.
      ``random`` selects k agents (anchor + k-1 random from component).
      Suppression parameters compute donor weights from anchor distance and
      are applied during form/paradigm mixing (not mentor-list membership).
    - ``turnover(persistence, seed)``: replaces mentors with learners (anchored when
      persistent). In non-persistent mode, rewires edges within existing components
      using kind/kind_params from network_params.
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
        self.seed = seed
        # Optional cache control for agent initialization
        self.cache_params = kwargs.get("cache_params", None)
        self.agents = self._build_agents(
            num_agents=num_agents,
            utterance_length=utterance_length,
            agent_params=agent_params,
            language_params=language_params,
            rng=random.Random(seed),
        )
        self.ilm_params = kwargs.get("ilm_params", None)
        self.semantics_params = kwargs.get("semantics_params", None)
        # Morphology built from mentor list: 1 mentor → copy, N>1 → mix (per_form/per_paradigm)
        if self.ilm_params:
            mentorship = self.ilm_params.get("mentorship", {})
            learner_cfg = {
                "mix": mentorship.get("mix", "per_form"),
                "seed": mentorship.get("seed"),
            }
            self.learner = make_learner(learner_cfg)
            # Persistent RNG for mentor assignment: seeded once so the sequence is
            # reproducible, but advances each generation so assignments vary.
            self._mentor_assign_rng = random.Random(mentorship.get("seed"))
        else:
            self.learner = None
        self.graph = net.build_graph(num_agents, network_params)
        self._sync_agents_with_graph(self.agents, self.graph)
        self.recompute_components()
        self.learners = []
        self.mentor_map = {}
        self.mentor_weight_map = {}
        self.anchor_map = {}
        self._pending_turnover_records: list = []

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
        morphs = util_build_morphologies_with_cache(
            num_agents=num_agents,
            language_params=language_params,
            rng=rng,
            cache_params=self.cache_params,
            seed=self.seed,
        )
        agents: List[Agent] = []
        for idx, morph in enumerate(morphs):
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
        compression_params: dict,
        compression_interval: int = 1,
        compression_start: int = 0,
    ) -> None:
        """Instantiate a cohort of learners (off-graph) with morphologies from mentors.

        Morphology is inherited from mentor_map: 1 mentor → copy, N>1 → mix.
        No learner-mentor communication; morphology is set at instantiation.
        Defaults: num_learners == number of mentors.
        """
        n = self.num_agents
        self.learners = []
        for i in range(n):
            mentor = self.agents[i]  # 1:1: learner i anchored to agent i
            m_blank = util_make_blank_morphology_like(mentor.morphology)
            learner = Agent(
                idx=len(self.agents) + i,  # off-graph index space
                morphology=m_blank,
                utterance_length=self.utterance_length,
                adoption_params=adoption_params,
                compression_params=compression_params,
                compression_interval=compression_interval,
                compression_start=compression_start,
            )
            # Apply learner function: copy or inherit from mentor(s)
            mentors_list = [
                self.agents[midx]
                for midx in self.mentor_map.get(i, [i])
            ]
            mentor_weights = self.mentor_weight_map.get(i)
            self.learner(
                mentor=mentor,
                learner=learner,
                mentors=mentors_list,
                mentor_weights=mentor_weights,
            )
            # Record forms that differ from the anchor (only meaningful with multiple mentors)
            track_form_changes = self.ilm_params.get("mentorship", {}).get("track_form_changes", True)
            if len(mentors_list) > 1 and track_form_changes:
                anchor_morph = mentor.morphology
                diffs = []
                for si in range(len(learner.morphology.stem_list)):
                    for ai in range(len(learner.morphology.affix_list)):
                        lf = learner.morphology.get_form(si, ai)
                        af = anchor_morph.get_form(si, ai)
                        if lf != af:
                            stem = learner.morphology.stem_list[si]
                            affix = learner.morphology.affix_list[ai]
                            diffs.append((stem, affix, af, lf))
                learner._cross_mentor_forms = random.sample(diffs, min(5, len(diffs))) if diffs else []
            else:
                learner._cross_mentor_forms = []
            self.learners.append(learner)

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
        k: Optional[int] = None,
        require_anchor: bool = True,  # ignored; anchor is always used (universal)
        seed: Optional[int] = None,
        n: Optional[int] = None,
        max_path_distance: Optional[int] = None,
        distance_suppression: Optional[str] = None,
        distance_decay: float = 1.0,
    ) -> None:
        """Assign mentors for each learner, constrained within components.

        mode: "connected" | "random" | "one_to_one"
            - connected: anchor + all graph neighbours (when k is unset); or anchor +
              up to k-1 neighbours (when k is set).
            - random: anchor + (k-1) random agents from component. k defaults to 1.
            - one_to_one: just the anchor
        Anchor is universal (1:1): learner i replaces agent i. Every mentor is sampled.
        n: if provided, use this many learner slots (allows running before learners exist).

        Suppression (both require anchor; "distance from what"):
            - max_path_distance: hard cutoff for donor weight (distance > threshold gets weight 0).
            - distance_suppression: "cutoff" | "linear" | "exponential" donor weighting
              by distance. "cutoff" uses max_path_distance. "linear": weight=1/(1+decay*d).
              "exponential": weight=exp(-decay*d). distance_decay tunes the falloff.
            Suppression affects per-form/per-paradigm donor choice, not mentor list membership.
        """
        num = n if n is not None else len(self.learners)
        if num <= 0:
            return
        if num != len(self.agents):
            raise ValueError(
                f"assign_mentors requires num_learners == num_agents (1:1); got n={num}, num_agents={len(self.agents)}"
            )
        mode = str(mode).lower()
        if mode == "random_from_k":
            mode = "random"  # merged: same behavior
        # For connected mode, k=None means "all neighbours" (no cap).
        # For other modes, k=None falls back to 1 (anchor only).
        k_int: Optional[int] = None if (k is None and mode == "connected") else max(1, int(k if k is not None else 1))
        # Anchor is universal: every mentor gets one learner; ensures no mentor is unsampled
        require_anchor = True
        # Any suppression requires an anchor (distance is measured from anchor)
        using_suppression = (
            (max_path_distance is not None and max_path_distance >= 0)
            or (distance_suppression is not None and str(distance_suppression).lower() != "none")
        )
        rng = random.Random(seed)

        comps = net.component_nodes(self.graph)
        mentor_to_comp = net.node_to_component(self.graph)
        self.mentor_map = {}
        self.mentor_weight_map = {}
        self.anchor_map = {}
        for i in range(num):
            anchor = i  # 1:1: learner i replaces agent i
            self.anchor_map[i] = anchor  # always set for turnover (which agent this learner replaces)
            comp_id = mentor_to_comp.get(anchor, 0)
            comp_nodes = comps.get(comp_id, [anchor])
            if mode == "connected":
                candidate_pool = net.neighbors_within_component(self.graph, anchor)
            elif mode == "random":
                candidate_pool = [n for n in comp_nodes if n != anchor]
            else:
                candidate_pool = []

            # Deduplicate and remove anchor from extras pool.
            candidate_pool = [
                n
                for n in dict.fromkeys(candidate_pool)
                if n != anchor
            ]
            extras: List[int] = []
            if k_int is None:
                # connected mode, no cap: use all neighbours
                extras = list(candidate_pool)
            else:
                extra_count = max(0, k_int - 1)
                if extra_count > 0 and candidate_pool:
                    shuffled = list(candidate_pool)
                    rng.shuffle(shuffled)
                    extras = shuffled[: min(extra_count, len(shuffled))]

            mentors = [anchor] + extras
            if not mentors:
                mentors = [anchor]
            mentor_weights = [1.0] * len(mentors)
            if using_suppression:
                supp = str(distance_suppression or "cutoff").lower()
                dists = net.node_distances_from(self.graph, anchor)
                if supp == "cutoff" and max_path_distance is not None and max_path_distance >= 0:
                    max_d = int(max_path_distance)
                    mentor_weights = [
                        1.0 if dists.get(m, 10**9) <= max_d else 0.0
                        for m in mentors
                    ]
                elif supp in ("linear", "exponential"):
                    decay = max(1e-9, float(distance_decay))
                    mentor_weights = []
                    for m in mentors:
                        d = dists.get(m, 10**9)
                        if supp == "linear":
                            w = 1.0 / (1.0 + decay * d)
                        else:
                            w = math.exp(-decay * d)
                        mentor_weights.append(w)
            if sum(mentor_weights) <= 0.0:
                mentor_weights = [1.0 if m == anchor else 0.0 for m in mentors]
            self.mentor_map[i] = mentors
            self.mentor_weight_map[i] = mentor_weights

    def add_learners(self) -> None:
        # Learners use the same adoption/compression policies as mentors (agents).
        adoption_cfg = self.agent_params.get("adoption_policy") or self.agent_params.get(
            "adoption_params", {}
        )
        compression_cfg = self.agent_params.get("compression_policy") or self.agent_params.get(
            "compression_params", {}
        )
        compression_interval = self.agent_params.get("compression_interval", 1)
        compression_start = self.agent_params.get("compression_start", 0)
        # Assign mentors (mix/seed are for learner fn, not assign_mentors)
        mentorship = dict(self.ilm_params.get("mentorship", {}))
        assign_params = {
            k: v for k, v in mentorship.items()
            if k in ("mode", "k", "require_anchor", "n", "max_path_distance", "distance_suppression", "distance_decay")
        }
        assign_params["seed"] = self._mentor_assign_rng.getrandbits(32)
        self.assign_mentors(n=self.num_agents, **assign_params)
        self.build_learners(
            adoption_params=adoption_cfg,
            compression_params=compression_cfg,
            compression_interval=compression_interval,
            compression_start=compression_start,
        )
        # Ensure learners receive semantics if enabled
        if getattr(self, "semantics_params", None):
            dim = int(self.semantics_params.get("dim", 8))
            seed_val = self.semantics_params.get("seed", None)
            attach_semantics_to_population(self, dim=dim, seed=seed_val)

    def generation_turnover(self) -> None:
        net_cfg = {k: v for k, v in self.ilm_params.get("network", {}).items()
                   if k != "rebuild_type"}
        self.add_learners()
        self.turnover(**net_cfg)

    def turnover(
        self,
        persistence: str = "persistent",
        rebuild_type: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Replace mentor agents with learners. Learners are created with morphology
        from mentors at instantiation; they immediately replace mentors every n generations."""
        # Snapshot turnover record (form_examples already computed during build_learners)
        self._pending_turnover_records.append({
            "mentor_map": {i: list(self.mentor_map.get(i, [i])) for i in range(len(self.agents))},
            "anchor_map": dict(self.anchor_map),
            "form_examples": {i: getattr(lr, "_cross_mentor_forms", []) for i, lr in enumerate(self.learners)},
        })
        if str(persistence).lower() == "persistent":
            # Replace mentor morphologies: learner i replaces agent i (1:1)
            for i, lr in enumerate(self.learners):
                tgt = self.anchor_map.get(i, i)
                self.agents[tgt].morphology = lr.morphology
        else:
            # Replace mentors by index, then rewire within each existing component
            for i, lr in enumerate(self.learners):
                if i < len(self.agents):
                    self.agents[i].morphology = lr.morphology
            # Rebuild edges per current connected component; inherit kind/kind_params from network_params
            kind = str(rebuild_type or self.network_params.get("kind", "scale_free"))
            kind_params = dict(self.network_params.get("kind_params", {}) or {})
            self.graph = net.rebuild_within_components(
                self.graph,
                kind=kind,
                seed=seed,
                kind_params=kind_params,
                respect_component_ids=True,
            )
            self._sync_agents_with_graph(self.agents, self.graph)
            self.recompute_components()
        # Clear learners for next generation
        self.learners = []
        self.mentor_map = {}
        self.mentor_weight_map = {}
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

    def set_compression_policy(self, **kwargs) -> None:
        """Change the compression policy for a subset of agents.

        Parameters
        ----------
        policy : dict
            Compression policy configuration (e.g., {"method": "snap_to_shape", "thresh": 0.7}).
            Must include a ``method`` key that maps to a registered policy.
        agent_selection : str | list[int], optional
            Which agents to update. Supported: "all" (default), "random", "component",
            "random_within_component", "degree_high", "degree_low", "agents", or a literal
            list of agent indices.
        selection_params : dict, optional
            Extra selection arguments:
            - fraction (for random/degree_* / random_within_component)
            - component_id (for component / random_within_component / degree_*)
            - agent_ids (for agents)
        seed : int, optional
            Random seed for reproducible selection when applicable.
        compression_interval : int, optional
            If provided, update how often compression runs (every N ticks after start).
        compression_start : int, optional
            If provided, update when compression begins. When a current tick is supplied,
            a value of N is interpreted as N ticks from now.
        current_tick : int, optional
            If provided, aligns the compression schedule with the simulation tick and
            uses it as the default start when compression_start is omitted.
        """
        from core.compression import make_policy as make_compress

        policy_cfg = kwargs.get("policy", {})
        agent_selection = kwargs.get("agent_selection", "all")
        selection_params = kwargs.get("selection_params", {}) or {}
        seed = kwargs.get("seed", None)
        compression_interval = kwargs.get("compression_interval")
        compression_start = kwargs.get("compression_start")
        current_tick = kwargs.get("current_tick")

        if not policy_cfg or "method" not in policy_cfg:
            print("\tWarning: No valid policy config provided, skipping compression policy change")
            return

        selected_agents = self._select_agents(agent_selection, selection_params, seed)
        if not selected_agents:
            print("\tWarning: No agents selected for compression policy change, skipping")
            return

        print(
            f"\tSetting compression policy '{policy_cfg.get('method')}' "
            f"for {len(selected_agents)} agents (selection={agent_selection})"
        )

        # Align compression schedule to the current tick if provided.
        if current_tick is not None:
            current_tick = int(current_tick)
            if compression_start is None:
                compression_start = current_tick
            else:
                compression_start = current_tick + int(compression_start)

        # Apply new compression policy to selected agents
        for agent_idx in selected_agents:
            agent = self.agents[int(agent_idx)]
            # Create a fresh policy instance for each agent (with their idx)
            agent_policy_cfg = dict(policy_cfg)
            agent_policy_cfg["agent_idx"] = agent.idx
            agent.compression_policy = make_compress(agent_policy_cfg)

            # Optionally update interval/start
            if compression_interval is not None:
                agent.compression_interval = max(1, int(compression_interval))
            if compression_start is not None:
                agent.compression_start = max(0, int(compression_start))
                # Reset schedule to align with the configured start.
                agent._compression_tick = agent.compression_start

    def set_adoption_policy(self, **kwargs) -> None:
        """Change the adoption policy for a subset of agents.

        Parameters
        ----------
        policy : dict, optional
            Adoption policy configuration (e.g.,
            {"method": "bernoulli", "p": 0.05, "novelty": 0.5}).
            Must include a ``method`` key that maps to a registered policy.
            For convenience, policy keys may also be provided directly in
            ``kwargs`` (e.g., method/p/novelty beside agent_selection).
        agent_selection : str | list[int], optional
            Which agents to update. Supported: "all" (default), "random",
            "component", "random_within_component", "degree_high",
            "degree_low", "agents", or a literal list of agent indices.
        selection_params : dict, optional
            Extra selection arguments:
            - fraction (for random/degree_* / random_within_component)
            - component_id (for component / random_within_component / degree_*)
            - agent_ids (for agents)
        seed : int, optional
            Random seed for reproducible selection and per-agent policy seeds.
        """
        from core.adoption import make_policy as make_adoption

        event_keys = {"agent_selection", "selection_params", "seed"}
        policy_cfg = kwargs.get("policy", None)
        if policy_cfg is None:
            policy_cfg = {k: v for k, v in kwargs.items() if k not in event_keys}
        policy_cfg = dict(policy_cfg or {})

        agent_selection = kwargs.get("agent_selection", "all")
        selection_params = kwargs.get("selection_params", {}) or {}
        seed = kwargs.get("seed", None)

        if not policy_cfg or "method" not in policy_cfg:
            print(
                "\tWarning: No valid policy config provided, "
                "skipping adoption policy change"
            )
            return

        selected_agents = self._select_agents(agent_selection, selection_params, seed)
        if not selected_agents:
            print("\tWarning: No agents selected for adoption policy change, skipping")
            return

        print(
            f"\tSetting adoption policy '{policy_cfg.get('method')}' "
            f"for {len(selected_agents)} agents (selection={agent_selection})"
        )

        rng = random.Random(seed) if seed is not None else None
        for agent_idx in selected_agents:
            agent = self.agents[int(agent_idx)]
            agent_policy_cfg = dict(policy_cfg)
            if rng is not None and "seed" not in agent_policy_cfg:
                agent_policy_cfg["seed"] = rng.getrandbits(32)
            agent.adoption_policy = make_adoption(agent_policy_cfg)

    def introduce_cascade(self, **kwargs) -> None:
        """Introduce a new phonological cascade to selected agents.

        Parameters
        ----------
        cascade_rules : list[str]
            List of rule names from rule_library to include in the new cascade
        agent_selection : str, default "all"
            How to select agents: "random", "component", "all", "degree_high",
            "degree_low", "random_within_component"
        selection_params : dict, optional
            Parameters for agent selection (e.g., fraction, component_id, etc.).
            For degree-based selection, `component_id` restricts ranking to that
            sub-population.
        cumulative : bool, default True
            Whether to apply the new cascade on current surface forms (True)
            or rebuild from UR forms (False). Note: this replaces the existing
            cascade; it does not merge rule sets.
        lexeme_classes_fn: str, default None
            A cascade can be associated with a function to set lexical classes
            for the morphology. If present, this function is called by the
            morphology's set_lexeme_classes method.
        seed : int, optional
            Random seed for reproducible agent selection
        """
        import core.phonology.rule_library as lib
        from core.phonology.phonrules import Cascade
        import core.phonology.phonrules as phonrules

        cascade_rules = kwargs.get("cascade_rules", [])
        agent_selection = kwargs.get("agent_selection", "all")
        selection_params = kwargs.get("selection_params", {})
        cumulative = kwargs.get("cumulative", True)
        seed = kwargs.get("seed", None)
        lexeme_classes_fn_name = kwargs.get("lexeme_classes_fn", None)
        lexeme_classes_fn = (
            load_comp(lexeme_classes_fn_name) if lexeme_classes_fn_name else None
        )
        # Build the new cascade
        rules = []
        for rule_name in cascade_rules:
            if rule_name not in phonrules.RULES:
                print(
                    f"\tWarning: Rule '{rule_name}' not found in rule library, skipping"
                )
                return
            rules.append(phonrules.RULES[rule_name])

        if not rules:
            print("\tNo valid rules found, skipping cascade introduction")
            return

        new_cascade = Cascade(*rules)
        print(f"\tIntroducing cascade with rules: {[r.name for r in rules]}")

        # Select agents based on strategy
        selected_agents = self._select_agents(agent_selection, selection_params, seed)

        # Apply cascade to selected agents
        for agent_idx in selected_agents:
            agent = self.agents[agent_idx]
            agent.morphology.set_cascade(new_cascade, cumulative=bool(cumulative))
            agent.mark_current_forms_seen()
            if lexeme_classes_fn:
                print(f"\tIntroducing lexeme classes with: {lexeme_classes_fn_name}")
                agent.morphology.set_lexeme_classes(lexeme_classes_fn)

        print(f"\tApplied cascade to {len(selected_agents)} agents")

    def _select_agents(self, strategy, params: dict, seed: int = None) -> List[int]:
        """Select a subset of mentor agents by strategy.

        Supported strategies (string):
        - "all"
        - "random" (selection_params: fraction)
        - "component" (selection_params: component_id)
        - "random_within_component" (selection_params: component_id, fraction)
        - "degree_high" / "degree_low" (selection_params: fraction, optional component_id)
        - "agents" (selection_params: agent_ids)

        Also accepts `strategy` as a literal list of agent indices.
        """
        import random

        params = dict(params or {})
        rng = random.Random(seed)
        num_agents = len(self.agents)

        # Explicit list of indices (accepts YAML list directly)
        if isinstance(strategy, list):
            return [int(i) for i in strategy if 0 <= int(i) < num_agents]

        # Explicit IDs in params can override the strategy name
        if "agent_ids" in params and params["agent_ids"] is not None:
            ids = params.get("agent_ids") or []
            return [int(i) for i in ids if 0 <= int(i) < num_agents]

        strategy = str(strategy or "all").lower()

        if strategy == "all":
            return list(range(num_agents))

        if strategy in {"agents", "agent_ids"}:
            ids = params.get("agent_ids") or []
            return [int(i) for i in ids if 0 <= int(i) < num_agents]

        if strategy == "random":
            fraction = float(params.get("fraction", 0.5))
            fraction = max(0.0, min(1.0, fraction))
            num_select = max(1, int(round(fraction * num_agents)))
            return rng.sample(range(num_agents), k=min(num_select, num_agents))

        if strategy == "component":
            component_id = int(params.get("component_id", 0))
            comp_map = self._component_map()
            if component_id in comp_map:
                return list(comp_map[component_id])
            print(
                f"\tWarning: Component {component_id} not found, selecting random agents"
            )
            return self._select_agents("random", params, seed)

        if strategy in {"degree_high", "degree_low"}:
            component_id = params.get("component_id", None)
            candidate_ids = list(range(num_agents))
            if component_id is not None:
                comp_map = self._component_map()
                comp_id = int(component_id)
                if comp_id in comp_map:
                    candidate_ids = list(comp_map[comp_id])
                else:
                    print(
                        f"\tWarning: Component {comp_id} not found, selecting random agents"
                    )
                    return self._select_agents("random", params, seed)

            if not candidate_ids:
                return []

            degrees = [(i, int(self.graph.degree(i))) for i in candidate_ids]
            degrees.sort(key=lambda x: x[1], reverse=(strategy == "degree_high"))
            fraction = float(params.get("fraction", 0.2))
            fraction = max(0.0, min(1.0, fraction))
            num_select = max(1, int(round(fraction * len(candidate_ids))))
            return [i for i, _ in degrees[: min(num_select, len(candidate_ids))]]

        if strategy == "random_within_component":
            component_id = int(params.get("component_id", 0))
            fraction = float(params.get("fraction", 0.5))
            fraction = max(0.0, min(1.0, fraction))
            comp_map = self._component_map()
            if component_id in comp_map:
                agents_in_component = list(comp_map[component_id])
                if not agents_in_component:
                    return []
                num_select = max(1, int(round(fraction * len(agents_in_component))))
                return rng.sample(
                    agents_in_component,
                    k=min(num_select, len(agents_in_component)),
                )
            print(
                f"\tWarning: Component {component_id} not found, selecting random agents"
            )
            return self._select_agents("random", params, seed)

        print(f"\tWarning: Unknown agent selection strategy '{strategy}', using random")
        return self._select_agents("random", params, seed)

    def recompute_components(self) -> None:
        """Update `Agent.component` labels from graph node attribute if present,
        otherwise from connected components."""
        # Prefer explicit node attribute 'component_id'
        comp_attr = nx.get_node_attributes(self.graph, "component_id")
        if comp_attr:
            for ag in self.agents:
                ag.component = int(comp_attr.get(ag.idx, 0))
                # Mirror onto morphology so downstream writers can read it directly
                ag.morphology.component = ag.component
            return
        # Fallback: derive from connected components
        comp_map = {}
        for comp_id, nodes in enumerate(nx.connected_components(self.graph)):
            for node in nodes:
                comp_map[node] = comp_id
        for ag in self.agents:
            ag.component = comp_map.get(ag.idx, 0)
            ag.morphology.component = ag.component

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
        # Objective cost metrics from StructuredAdoption (when used).
        # Detect whether any agent uses StructuredAdoption so the columns are
        # present from tick 0 onward (even before the first adoption call) to
        # keep the pop_statistics.txt header stable.
        from core.adoption import StructuredAdoption as _SA
        has_structured = any(
            isinstance(getattr(ag, "adoption_policy", None), _SA)
            for ag in self.agents
        )
        obj_costs = []
        obj_deltas = []
        for agent in self.agents:
            stats = getattr(agent, "_adoption_stats", None)
            if stats is None:
                continue
            j_before = stats.get("objective_j_before")
            j_after = stats.get("objective_j_after")
            if j_before is not None and j_after is not None:
                obj_costs.append(float(j_after))
                obj_deltas.append(float(j_after) - float(j_before))
        if obj_costs:
            reward["mean_objective_cost"] = sum(obj_costs) / len(obj_costs)
            reward["mean_objective_delta"] = sum(obj_deltas) / len(obj_deltas)
        elif has_structured:
            # No data yet (tick 0); emit zeros so the TSV header includes them.
            reward["mean_objective_cost"] = 0.0
            reward["mean_objective_delta"] = 0.0

        reward["total"] = sum(reward.values())
        return reward
