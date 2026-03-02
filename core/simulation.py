from core.population import Population
from core.scheduler import make_scheduler, Scheduler
from core.metrics import DataCollector


class Simulation:
    """Orchestrates a full simulation run over a population of agents.

    Simulation wires together a ``Population`` (agents + network), a scheduling
    scheduler, an event system, and a ``DataCollector`` for outputs. It supports
    phased or single-phase scheduling and optional intergenerational learning
    (ILM) when configured via ``ilm_params``.

    Parameters
    ----------
    iterations : int
        Number of ticks to run.
    scheduler_params : dict
        Configuration passed to ``core.scheduler.make_scheduler``. Determines
        agent grouping (emit groups) and update mode (barrier vs inline).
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
    scheduler : Scheduler
        Scheduler determining agent action order per tick.
    collector : DataCollector
        Output coordinator for per-tick and end-of-run artifacts.
    _ilm_cfg : dict | None
        ILM configuration if provided.
    _ilm_ticks_per_generation : int
        Number of ticks per generation rollover when ILM is active.
    _ilm_utterances : int
        (Deprecated) Previously: utterances per tick. ILM now uses morphology
        inheritance only at instantiation; no learner-mentor communication.
    _ilm_tick_in_generation : int
        Tick counter within the current generation under ILM.

    Behavior
    --------
    - ``step(t)``: applies scheduled events for tick ``t``; runs communication,
      adoption finalisation, and compression according to the chosen scheduler;
      performs ILM delivery and generation turnover (if enabled); records outputs
      via the ``DataCollector``.
    - ``run()``: writes an initial tick-0 snapshot, iterates ``step`` for all
      ticks, finalizes summary plots/animations, and returns ``None``.
    """

    def __init__(
        self,
        iterations: int,
        scheduler_params: dict,
        events: dict,
        collector_params: dict,
        population_params: dict,
        **kwargs,
    ):
        self.iterations = iterations
        self.population = Population(**population_params, **kwargs)
        self.events = events
        # Build new scheduler (required)
        sched_cfg = (
            dict(scheduler_params or {}) if isinstance(scheduler_params, dict) else {}
        )
        kind = str(sched_cfg.pop("kind", None))
        seed = sched_cfg.pop("seed", None)
        self.scheduler: Scheduler = make_scheduler(
            kind=kind, n=len(self.population), seed=seed, **sched_cfg
        )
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
            self._apply_event(ev, current_tick=t)
        # Scheduler path: emit groups with optional inline adoption, then barrier (if any), then refinement
        plan = self.scheduler.plan_step(t)
        for group in plan["emit_groups"]:
            # Emit using speak + hear for clarity and future parallelization
            emitted: list[tuple[int, int, int, int, str]] = []
            for idx in group:
                speaker = self.population.agents[idx]
                partners = speaker.contact_policy(speaker.other_agents)
                emitted.extend(speaker.produce_messages(partners))
            # Deliver
            for s_id, r_id, stem_idx, aff_idx, form in emitted:
                listener = self.population.agents[r_id]
                speaker = self.population.agents[s_id]
                listener.hear(
                    speaker=speaker,
                    stem_index=stem_idx,
                    affix_index=aff_idx,
                    form=form,
                )
            if str(plan.get("update_mode", "barrier")).lower() == "inline":
                # Inline: adopt only for listeners touched in this substep
                touched = {r for _, r, _, _, _ in emitted}
                for r_id in touched:
                    self.population.agents[r_id].adopt_heard()
        if str(plan.get("update_mode", "barrier")).lower() == "barrier":
            for ag in self.population.agents:
                ag.adopt_heard()
        for idx in plan["refine_order"]:
            self.population.agents[idx].perform_scheduled_compression()

        # ILM per-tick generation rollover (no learner-mentor communication;
        # learners receive morphology only at instantiation via random_from_k)
        if self._ilm_cfg:
            self._ilm_tick_in_generation += 1
            if self._ilm_tick_in_generation >= self._ilm_ticks_per_generation:
                self.population.generation_turnover()
                self._ilm_tick_in_generation = 0

        # Generate outputs via collector
        self.collector.report_tick(self.population, t)

    def _apply_event(self, ev, current_tick: int) -> None:
        etype = str(ev.get("type", "")).lower()
        params = dict(ev.get("params", {}))
        if etype == "split":
            self.population.split(**params)
        elif etype == "merge":
            self.population.merge(**params)
        elif etype == "cascade":
            self.population.introduce_cascade(**params)
        elif etype in ("compression_policy", "set_compression_policy"):
            self.population.set_compression_policy(current_tick=current_tick, **params)

    def run(self):
        self.collector.report_tick(self.population, 0)
        for t in range(1, self.iterations + 1):
            self.step(t)
        self.collector.finalise_reports()
        return
