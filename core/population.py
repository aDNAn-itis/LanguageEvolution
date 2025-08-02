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
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence

import networkx as nx

import core.network as net
import core.phonology.phonrules as phonrules
from core.lexicon import Lexicon, gen_relative_frequencies
from core.morphology.morphology import Morphology
from core.agent import Agent
from core.adoption import make_policy as make_adopt
from core.extension import make_policy as make_ext
from contact import make_policy as make_contact  # NEW

# ───────────────────────────── config structures ──────────────────────────── #

@dataclass
class GrammarConfig:
    """Shared linguistic resources (one per *population*)."""

    stems: Lexicon
    affixes: Lexicon
    rule_bundles: Sequence[Sequence[phonrules.Rule]]

    num_stems: int = 1_000
    num_affixes: int = 10
    num_dialects: int = 1

    dialect_different_stems: int = 0
    dialect_different_affixes: int = 0
    agent_is_dialect: bool = False

    # optional fixed affix list
    affix_list: Optional[Sequence[str]] = None
    split_affix_list_among_agents: bool = False

    # reproducibility
    seed: Optional[int] = None


@dataclass
class AgentConfig:
    """Per-agent behavioural knobs."""

    adoption_policy: Mapping[str, Any] = field(
        default_factory=lambda: {"kind": "bernoulli", "p": 0.01}
    )
    extension_policy: Mapping[str, Any] = field(
        default_factory=lambda: {"kind": "analogy"}
    )
    contact_policy: Mapping[str, Any] = field(        # NEW
        default_factory=lambda: {"kind": "random"}
    )


@dataclass
class NetworkConfig:
    """How to connect the agents."""

    kind: str = "scale_free"  # or "log_normal"
    seed: Optional[int] = None


@dataclass
class PopulationConfig:
    """Everything needed to build a :class:`Population`."""

    num_agents: int
    grammar: GrammarConfig
    agent: AgentConfig = field(default_factory=AgentConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)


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
        return cls(agents, graph)

    # ─────────────────────────── helper methods ───────────────────────────── #

    # 1. agents -------------------------------------------------------------- #
    @staticmethod
    def _build_agents(cfg: PopulationConfig, rng: random.Random) -> List[Agent]:
        gcfg = cfg.grammar
        acfg = cfg.agent

        # global pools
        stem_pool = gcfg.stems.random(gcfg.num_stems, rng=rng)
        base_affixes = (
            list(gcfg.affix_list)
            if gcfg.affix_list is not None
            else gcfg.affixes.random(gcfg.num_affixes, rng=rng)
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
                adoption_policy=make_adopt(**acfg.adoption_policy),
                extension_policy=make_ext(**acfg.extension_policy),
                contact_policy=make_contact(**acfg.contact_policy),  # NEW
            )
            agents.append(agent)
        return agents

    # 2. graph --------------------------------------------------------------- #
    @staticmethod
    def _build_graph(cfg: PopulationConfig, agents: List[Agent]) -> nx.Graph:
        ncfg = cfg.network
        adjacency = net.build_neighbor_lists(cfg.num_agents, ncfg.kind, ncfg.seed)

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

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Population | {len(self)} agents, {self.num_edges()} edges>"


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
