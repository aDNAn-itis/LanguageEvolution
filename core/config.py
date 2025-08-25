from core.lexicon.lexicon import Lexicon
from typing import Sequence, Optional, Mapping, Any, List
from dataclasses import dataclass, field
from core.phonology import phonrules

@dataclass
class GifsConfig:
    build_during_run: bool = False
    build_at_end: bool = True


@dataclass
class AgentStatsConfig:
    detailed_stats: bool = True
    lexicons: bool = True
    signatures: bool = True
    images: bool = True


@dataclass
class PopStatsConfig:
    write_timeseries: bool = True
    morph_frames: bool = True
    network_frames: bool = True


@dataclass
class SummaryStatsConfig:
    finalize_plots: bool = True
    gifs: GifsConfig = field(default_factory=GifsConfig)


@dataclass
class OutputConfig:
    """Controls what outputs are produced and how often, grouped by directory."""

    interval: int = 1
    agent_stats: AgentStatsConfig = field(default_factory=AgentStatsConfig)
    pop_stats: PopStatsConfig = field(default_factory=PopStatsConfig)
    summary_stats: SummaryStatsConfig = field(default_factory=SummaryStatsConfig)

    @classmethod
    def from_dict(cls, cfg: dict) -> "OutputConfig":
        if not isinstance(cfg, dict):
            return cls()
        agent_raw = cfg.get("agent_stats", {}) or {}
        pop_raw = cfg.get("pop_stats", {}) or {}
        summ_raw = cfg.get("summary_stats", {}) or {}
        gifs_raw = (summ_raw.get("gifs", {}) or {}) if isinstance(summ_raw, dict) else {}

        agent = AgentStatsConfig(
            detailed_stats=bool(agent_raw.get("detailed_stats", True)),
            lexicons=bool(agent_raw.get("lexicons", True)),
            signatures=bool(agent_raw.get("signatures", True)),
            images=bool(agent_raw.get("images", True)),
        )
        pop = PopStatsConfig(
            write_timeseries=bool(pop_raw.get("write_timeseries", True)),
            morph_frames=bool(pop_raw.get("morph_frames", True)),
            network_frames=bool(pop_raw.get("network_frames", True)),
        )
        summ = SummaryStatsConfig(
            finalize_plots=bool(summ_raw.get("finalize_plots", True)),
            gifs=GifsConfig(
                build_during_run=bool(gifs_raw.get("build_during_run", False)),
                build_at_end=bool(gifs_raw.get("build_at_end", True)),
            ),
        )
        return cls(
            interval=int(cfg.get("interval", 1)),
            agent_stats=agent,
            pop_stats=pop,
            summary_stats=summ,
        )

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
    output: OutputConfig = field(default_factory=OutputConfig)
