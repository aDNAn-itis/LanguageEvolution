#!/usr/bin/env python3
"""
Demonstration of phonological cascade events in language evolution simulation.

This example shows how to introduce new phonological rules at specific times
during a simulation, with different agent selection strategies.
"""

from core.simulation import Simulation

def main():
    # Define cascade events that will be introduced at different times
    events = {
        # Event 1: Introduce voicing assimilation to random 30% of agents at tick 5
        5: [{
            "type": "cascade",
            "params": {
                "cascade_rules": ["VoicingAssimilation"],
                "agent_selection": "random",
                "selection_params": {"fraction": 0.3},
                "cumulative": True,  # Add to existing cascade
                "seed": 123
            }
        }],
        
        # Event 2: Introduce nasal assimilation to high-degree agents at tick 10
        10: [{
            "type": "cascade", 
            "params": {
                "cascade_rules": ["NasalAssimilation"],
                "agent_selection": "degree_high",
                "selection_params": {"fraction": 0.4},
                "cumulative": True,
                "seed": 456
            }
        }],
        
        # Event 3: Introduce radical changes to all agents at tick 15
        15: [{
            "type": "cascade",
            "params": {
                "cascade_rules": ["DelSchwa", "Apocope", "Fronting"],
                "agent_selection": "all",
                "cumulative": True,
                "seed": 789
            }
        }],
        
        # Event 4: Replace all cascades with a conservative set at tick 20
        20: [{
            "type": "cascade",
            "params": {
                "cascade_rules": ["Deaccent", "IambicReversal", "ReduceVowelAfterNonAccent"],
                "agent_selection": "all", 
                "cumulative": False,  # Replace existing cascade
                "seed": 101112
            }
        }]
    }
    
    # Create simulation with cascade events
    sim = Simulation(
        iterations=25,
        scheduler_params={"kind": "sync"},
        events=events,
        collector_params={
            "log_frequency": 5,
            "data_dir": "data/cascade_demo",
            "overwrite_output_dir": True,
            "agent_stats": {
                "detailed_stats": True, 
                "lexicons": True, 
                "images": True, 
                "signatures": True
            },
            "pop_stats": {
                "write_timeseries": True, 
                "morph_frames": True, 
                "signature_prevalence": True, 
                "network_frames": True
            },
            "summary_stats": {
                "finalise_plots": True, 
                "gifs": {"build_during_run": False, "build_at_end": True}
            }
        },
        population_params={
            "num_agents": 15,
            "utterance_length": 30,
            "agent_params": {
                "adoption_params": {"method": "bernoulli", "p": 0.05},
                "lexicon_update_params": {
                    "steps": [
                        {"induction": {"method": "tree", "params": {"prob": 0.0001}}},
                        {"compression": {"method": "drastic", "params": {"thresh": 0.6}}}
                    ],
                    "schedule": {"k": 5, "repeat": False, "stages": [
                        {"run": ["induction"]}, 
                        {"run": ["compression"]}
                    ]}
                }
            },
            "network_params": {"kind": "scale_free", "kind_params": {"m": 2}, "seed": 42},
            "language_params": {
                "stems": {"template": "CVC", "count": 50},
                "affixes": {"template": "VC", "count": 6},
                "phonology": {"rules": ["Deaccent", "IambicReversal"]},  # Initial conservative rules
                "dialects": 2,
                "dialect_different_stems": 5,
                "dialect_different_affixes": 2,
            },
            "seed": 42,
        },
    )
    
    print("Running cascade events demonstration...")
    print("Events will be introduced at ticks: 5, 10, 15, 20")
    print("Check the output in data/cascade_demo/ for results")
    
    sim.run()
    print("Cascade events demo completed!")

if __name__ == "__main__":
    main()
