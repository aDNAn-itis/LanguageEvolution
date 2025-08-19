from core.lexicon.lexicon import Lexicon
from typing import Sequence, Optional, Mapping, Any, List
from dataclasses import dataclass, field
from core.phonology import phonrules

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

    # Use "method" consistently across factories (adoption/contact/extension)
    adoption_policy: Mapping[str, Any] = field(
        default_factory=lambda: {"method": "bernoulli", "p": 0.01}
    )
    extension_policy: Mapping[str, Any] = field(
        default_factory=lambda: {"method": "drastic"}
    )
    contact_policy: Mapping[str, Any] = field(        # NEW
        default_factory=lambda: {"method": "random"}
    )
    utterance_length: int = 1  # Number of forms to share per conversation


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


@dataclass
class SchedulerConfig:
    kind: str = "sequential"   # seq | random | phased
    seed: Optional[int] = None
    comm_order: str = "sequential"  # for phased scheduler
    ext_order: str = "sequential"   # for phased scheduler

@dataclass
class SimulationConfig:
    population: PopulationConfig
    ticks: int = 10
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data_dir: str = "data/default"
    overwrite_output_dir: bool = False
