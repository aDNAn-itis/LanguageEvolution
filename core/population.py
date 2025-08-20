"""Population management (config-driven, v3).

**Changes in this version**

* Support **ContactPolicy** (who/which neighbours to talk to).
* `AgentConfig` gains a `contact_policy` mapping mirroring the adoption &
  extension policy knobs.
* `Population._build_agents` now instantiates that policy via
  `contact.make_policy(**cfg.contact_policy)` and passes it into each
  `Agent`.
"""

import random
from typing import List, Optional, Sequence, Dict
import math
from collections import defaultdict

import networkx as nx

import core.network as net
import core.phonology.phonrules as phonrules
from core.lexicon.lexicon import gen_relative_frequencies
from core.forms.morphology import Morphology
from core.agent import Agent
from core.adoption import make_policy as make_adopt
from core.extension import make_policy as make_ext
from core.contact import make_policy as make_contact  
from core.config import PopulationConfig, GrammarConfig

# ──────────────────────────────── Population ──────────────────────────────── #

class Population:
    """A collection of :class:`core.agent.Agent`s plus their social graph."""

    # construction ----------------------------------------------------------- #

    def __init__(self, agents: List[Agent], graph: nx.Graph) -> None:
        self.agents = agents
        self.graph = graph

    # preferred factory ------------------------------------------------------- #
    @classmethod
    def from_config(cls, cfg: PopulationConfig) -> "Population":
        rng = random.Random(cfg.grammar.seed)

        agents = cls._build_agents(cfg, rng)
        graph = cls._build_graph(cfg, agents)
        # Assign connected component ids to agents for downstream analysis
        comp_map = {}
        for comp_id, nodes in enumerate(nx.connected_components(graph)):
            for node in nodes:
                comp_map[node] = comp_id
        for ag in agents:
            ag.component = comp_map.get(ag.idx, 0)
        return cls(agents, graph)

    # ─────────────────────────── helper methods ───────────────────────────── #

    # 1. agents -------------------------------------------------------------- #
    @staticmethod
    def _build_agents(cfg: PopulationConfig, rng: random.Random) -> List[Agent]:
        gcfg = cfg.grammar
        acfg = cfg.agent

        # global pools
        stem_pool = gcfg.stems.random(gcfg.num_stems)
        base_affixes = (
            list(gcfg.affix_list)
            if gcfg.affix_list is not None
            else gcfg.affixes.random(gcfg.num_affixes)
        )

        per_agent_affixes = _maybe_split_affixes(
            base_affixes, cfg.num_agents, gcfg
        )

        cascades = _make_cascades(gcfg.rule_bundles, gcfg.num_dialects)

        dial_stems, dial_affixes = _make_dialects(
            stem_pool,
            base_affixes,
            gcfg.num_dialects,
            gcfg.dialect_different_stems,
            gcfg.dialect_different_affixes,
            rng,
        )

        agents: List[Agent] = []
        for idx in range(cfg.num_agents):
            d_idx = idx if gcfg.agent_is_dialect else rng.randrange(gcfg.num_dialects)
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
                adoption_policy=make_adopt(acfg.adoption_policy),
                extension_policy=make_ext(acfg.extension_policy),
                contact_policy=make_contact(acfg.contact_policy),  # NEW
                utterance_length=acfg.utterance_length,
            )
            agents.append(agent)
        return agents

    # 2. graph --------------------------------------------------------------- #
    @staticmethod
    def _build_graph(cfg: PopulationConfig, agents: List[Agent]) -> nx.Graph:
        ncfg = cfg.network
        adjacency = net.build_neighbor_lists(cfg.num_agents, ncfg.kind, seed=ncfg.seed)

        G = nx.Graph()
        G.add_nodes_from(range(cfg.num_agents))
        for i, nbrs in enumerate(adjacency):
            for j in nbrs:
                G.add_edge(i, j)
                agents[i].connect(agents[j])  # legacy `.other_agents`
        return G

    # utilities -------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.agents)

    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    def __repr__(self) -> str:  
        return f"<Population | {len(self)} agents, {self.num_edges()} edges>"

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
            try:
                all_signatures.extend(agent.morphology.all_signatures())
            except Exception:
                # Fall back in case morphology doesn't expose all_signatures
                all_signatures.extend(agent.morphology.signatures)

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
        try:
            reward["num_components"] = nx.number_connected_components(self.graph)
        except Exception:
            reward["num_components"] = 1.0
        reward["total"] = sum(reward.values())
        return reward


# ────────────────────────── module-private helpers ────────────────────────── #

def _maybe_split_affixes(
    base_affixes: List[str],
    num_agents: int,
    cfg: GrammarConfig,
) -> Optional[List[List[str]]]:
    if not (cfg.split_affix_list_among_agents and cfg.affix_list is not None):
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
    stem_pool: List[str],
    base_affixes: List[str],
    num_dialects: int,
    diff_stems: int,
    diff_affixes: int,
    rng: random.Random,
) -> tuple[List[List[str]], List[List[str]]]:
    def perturb(lst: List[str], k: int) -> List[str]:
        if k <= 0:
            return lst
        out = lst.copy()
        for pos in rng.sample(range(len(lst)), k=min(k, len(lst))):
            out[pos] = rng.choice(lst)
        return out

    dial_stems = [perturb(stem_pool, diff_stems) for _ in range(num_dialects)]
    dial_affixes = [perturb(base_affixes, diff_affixes) for _ in range(num_dialects)]
    return dial_stems, dial_affixes
