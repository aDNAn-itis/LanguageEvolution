#!/usr/bin/env python3
"""
Demonstration: Applying different phonological cascades to different 
sub-populations (components) at the same timestep.

This shows that after a population split, you can target each component
with distinct phonological changes.
"""

from core.simulation import Simulation


def main():
    # Events: split at tick 2, then apply DIFFERENT cascades to each component at tick 3
    events = {
        2: [
            {
                "type": "split",
                "params": {
                    "num_components": 2,
                    "within_kind": "keep",
                    "partition_method": "random",
                    "seed": 42,
                },
            }
        ],
        3: [
            # Component 0 gets FinalDevoicing - devoices word-final consonants (b→p, d→t, etc.)
            {
                "type": "cascade",
                "params": {
                    "cascade_rules": ["FinalDevoicing"],
                    "agent_selection": "component",
                    "selection_params": {"component_id": 0},
                    "cumulative": True,
                    "seed": 100,
                },
            },
            # Component 1 gets IntervocalicVoicing - voices consonants between vowels (p→b, t→d, etc.)
            {
                "type": "cascade",
                "params": {
                    "cascade_rules": ["IntervocalicVoicing"],
                    "agent_selection": "component",
                    "selection_params": {"component_id": 1},
                    "cumulative": True,
                    "seed": 200,
                },
            },
        ],
    }

    sim = Simulation(
        iterations=4,
        scheduler_params={"kind": "sync"},
        events=events,
        collector_params={
            "log_frequency": 1,
            "data_dir": "data/multi_component_cascade_demo",
            "overwrite_output_dir": True,
            "agent_stats": {"detailed_stats": False, "lexicons": False},
            "pop_stats": {"write_timeseries": False},
            "summary_stats": {"finalise_plots": False},
        },
        population_params={
            "num_agents": 6,
            "utterance_length": 10,
            "agent_params": {
                "adoption_params": {"method": "bernoulli", "p": 0.1},
                "compression_params": {"method": "drastic", "thresh": 0.6},
                "compression_interval": 100,  # Don't compress during demo
            },
            "network_params": {"kind": "complete", "seed": 42},
            "language_params": {
                "stems": {"template": "S_CVC", "count": 10},
                "affixes": {"template": "S_VC", "count": 3},
                "phonology": {"rules": []},  # Start with no rules
                "dialects": 1,
                "dialect_different_stems": 0,
            },
            "seed": 42,
        },
    )

    print("=" * 60)
    print("MULTI-COMPONENT CASCADE DEMO")
    print("=" * 60)
    print("\nPlan:")
    print("  - Tick 2: Split population into 2 components")
    print("  - Tick 3: Apply FinalDevoicing to component 0 (b→p, d→t at word end)")
    print("            Apply IntervocalicVoicing to component 1 (p→b, t→d between vowels)")
    print()

    # Capture cascade info before/after
    def show_agent_cascades(label):
        print(f"\n{label}")
        print("-" * 50)
        for agent in sim.population.agents:
            cascade = agent.morphology.cascade
            rule_names = cascade.rule_names if cascade.rule_names else ["(none)"]
            print(f"  Agent {agent.idx:2d} | Component {agent.component} | Rules: {rule_names}")

    show_agent_cascades("INITIAL STATE (tick 0):")

    # Run tick by tick to show what happens
    for t in range(1, 5):
        print(f"\n{'=' * 60}")
        print(f"RUNNING TICK {t}")
        print("=" * 60)
        sim.step(t)
        show_agent_cascades(f"AFTER TICK {t}:")
    
    # Show sample words from each component
    print("\n" + "=" * 60)
    print("SAMPLE WORDS BY COMPONENT")
    print("=" * 60)
    
    # Group agents by component
    comp0_agents = [a for a in sim.population.agents if a.component == 0]
    comp1_agents = [a for a in sim.population.agents if a.component == 1]
    
    # Pick one agent from each component to show forms
    if comp0_agents:
        agent0 = comp0_agents[0]
        print(f"\nCOMPONENT 0 (Agent {agent0.idx}) - Rules: {agent0.morphology.cascade.rule_names}")
        print("-" * 70)
        print(f"{'Stem':<12} {'Affix':<8} {'UR (underlying)':<25} {'SR (surface)':<25}")
        print("-" * 70)
        morph = agent0.morphology
        # Show first 5 stem x first 2 affix combinations
        for stem_idx in range(min(5, len(morph.stem_list))):
            for aff_idx in range(min(2, len(morph.affix_list))):
                stem = morph.stem_list[stem_idx]
                affix = morph.affix_list[aff_idx]
                ur = stem + "+" + affix  # underlying representation
                sr = morph.get_form(stem_idx, aff_idx)  # surface representation
                print(f"{stem:<12} {affix:<8} {ur:<25} {sr:<25}")
    
    if comp1_agents:
        agent1 = comp1_agents[0]
        print(f"\nCOMPONENT 1 (Agent {agent1.idx}) - Rules: {agent1.morphology.cascade.rule_names}")
        print("-" * 70)
        print(f"{'Stem':<12} {'Affix':<8} {'UR (underlying)':<25} {'SR (surface)':<25}")
        print("-" * 70)
        morph = agent1.morphology
        # Show first 5 stem x first 2 affix combinations
        for stem_idx in range(min(5, len(morph.stem_list))):
            for aff_idx in range(min(2, len(morph.affix_list))):
                stem = morph.stem_list[stem_idx]
                affix = morph.affix_list[aff_idx]
                ur = stem + "+" + affix
                sr = morph.get_form(stem_idx, aff_idx)
                print(f"{stem:<12} {affix:<8} {ur:<25} {sr:<25}")


if __name__ == "__main__":
    main()

