from core.population import Population
from core.subroutine import make_subroutine, PhasedSubroutine
from core.metrics import DataCollector


class Simulation:
    """Orchestrates a full simulation run over a population of agents.

    Simulation wires together a ``Population`` (agents + network), a scheduling
    subroutine, an event system, and a ``DataCollector`` for outputs. It supports
    phased or single-phase scheduling and optional intergenerational learning
    (ILM) when configured via ``ilm_params``.

    Parameters
    ----------
    iterations : int
        Number of ticks to run.
    subroutine_params : dict
        Configuration passed to ``core.subroutine.make_subroutine``. Determines
        whether a phased scheduler (communication/adoption/extension) or a
        standard single-phase order is used.
    events : dict
        Mapping from tick (int) to a list of event specifications
        ``{"type": str, "params": dict}``. Supported types: ``split`` and
        ``merge``; see ``Population.split``/``Population.merge`` for parameters.
    collector_params : dict
        Configuration forwarded to ``core.metrics.DataCollector``.
    population_params : dict
        Configuration forwarded to ``core.population.Population`` (agent/network/
        language setup). ``ilm_params`` may be supplied here or via ``**kwargs``.
    **kwargs
        Additional parameters forwarded to ``Population``. Recognized key:
        ``ilm_params`` to enable ILM with keys ``ticks_per_generation`` and
        ``utterances``. Mentorship and learner details are handled by
        ``Population`` once ILM is enabled.

    Attributes
    ----------
    iterations : int
        Total number of ticks to execute.
    population : Population
        The simulated population of agents and their network.
    events : dict
        Scheduled graph-structure events keyed by tick.
    subroutine : Subroutine | PhasedSubroutine
        Scheduler determining agent action order per tick.
    collector : DataCollector
        Output coordinator for per-tick and end-of-run artifacts.
    _ilm_cfg : dict | None
        ILM configuration if provided.
    _ilm_ticks_per_generation : int
        Number of ticks per generation rollover when ILM is active.
    _ilm_utterances : int
        Number of utterances mentors deliver to learners each tick under ILM.
    _ilm_tick_in_generation : int
        Tick counter within the current generation under ILM.

    Behavior
    --------
    - ``step(t)``: applies scheduled events for tick ``t``; runs communication,
      adoption finalization, and extension according to the chosen subroutine;
      performs ILM delivery and generation turnover (if enabled); records outputs
      via the ``DataCollector``.
    - ``run()``: writes an initial tick-0 snapshot, iterates ``step`` for all
      ticks, finalizes summary plots/animations, and returns ``None``.
    """

    def __init__(
        self,
        iterations: int,
        subroutine_params: dict,
        events: dict,
        collector_params: dict,
        population_params: dict,
        **kwargs,
    ):
        self.iterations = iterations
        self.population = Population(**population_params, **kwargs)
        self.events = events
        self.subroutine = make_subroutine(n=len(self.population), **subroutine_params)
        self.collector = DataCollector(**collector_params)

        print("initializing simulation")

        # ILM configuration (presence enables ILM)
        self._ilm_cfg = kwargs.get("ilm_params", None)
        if self._ilm_cfg:
            self._ilm_ticks_per_generation = int(
                self._ilm_cfg.get("ticks_per_generation", 1)
            )
            self._ilm_utterances = int(self._ilm_cfg.get("utterances", 100))
            self.population.add_learners()
            self._ilm_tick_in_generation = 0

        # Optional semantics are now handled by Population
        self._sem_cfg = kwargs.get("semantics_params", None)

    # single tick
    def step(self, t: int) -> None:
        print(f"step {t}")
        # Apply any scheduled events before agent actions
        for ev in self.events.get(t, []):
            self._apply_event(ev)
        if isinstance(self.subroutine, PhasedSubroutine):
            # Communication phase: all agents communicate
            for idx in self.subroutine.get_communication_order():
                self.population.agents[idx].communicate()
            # Adoption commit phase: let agents finalize buffered adoptions
            for ag in self.population.agents:
                ag.adopt_from_buffer()

            # Extension phase: all agents extend
            for idx in self.subroutine.get_extension_order():
                self.population.agents[idx].extend()
        else:
            # Standard single-phase scheduling
            for idx in self.subroutine.order():
                self.population.agents[idx].step()

        # ILM per-tick delivery and generation rollover
        if self._ilm_cfg:
            self.population.deliver_to_learners(self._ilm_utterances)
            self._ilm_tick_in_generation += 1
            if self._ilm_tick_in_generation >= self._ilm_ticks_per_generation:
                self.population.generation_turnover()
                self._ilm_tick_in_generation = 0

        # Generate outputs via collector
        self.collector.report_tick(self.population, t)

    def _apply_event(self, ev) -> None:
        etype = str(ev.get("type", "")).lower()
        params = dict(ev.get("params", {}))
        if etype == "split":
            self.population.split(**params)
        elif etype == "merge":
            self.population.merge(**params)

    def run(self):
        self.collector.report_tick(self.population, 0)
        for t in range(1, self.iterations + 1):
            self.step(t)
        self.collector.finalise_reports()
        return
