from core.simulation import Simulation

def build_params():
    iterations = 30
    subroutine_params = {"kind": "phased"}  # or "sequential" / "random"
    events = {}  # {5: [{"type": "split", "params": {"num_components": 2}}]}

    collector_params = {
        "log_frequency": 10,
        "data_dir": "data/minimal_demo",
        "overwrite_output_dir": True,
        "agent_stats": {
            "detailed_stats": False,
            "lexicons": False,
            "images": False,
            "signatures": False,
        },
        "pop_stats": {
            "write_timeseries": True,
            "morph_frames": False,
            "signature_prevalence": False,
            "network_frames": False,
            # "fixed_scales": {"entropy": {"vmin":0, "vmax":1}, "complexity": {"vmin":0, "vmax":4}},
        },
        "summary_stats": {"finalise_plots": False, "gifs": {"build_during_run": False, "build_at_end": False}},
    }

    population_params = {
        "num_agents": 12,
        "utterance_length": 20,
        "agent_params": {
            "adoption_params": {"method": "bernoulli", "p": 0.02},
            "lexicon_update_params": {
                "steps": [
                    {"compression": {"method": "drastic", "thresh": 0.9}},
                    {"induction": {"method": "tree", "prob": 1e-4}},
                ],
                "schedule": {"k": 0, "repeat": True, "stages": []},
            },
            # "contact_policy_params": {"method": "broadcast"},
        },
        "network_params": {"kind": "scale_free", "kind_params": {"m": 1}, "seed": 7},
        "language_params": {
            "stems": {"template": "CVC", "other_templates": [], "count": 50},
            "affixes": {"template": "VC", "count": 6},
            "phonology": {"rules": []},
            "dialects": 1,
            "dialect_different_stems": 0,
            "dialect_different_affixes": 0,
        },
        "seed": 123,
    }

    return iterations, subroutine_params, events, collector_params, population_params

def main():
    iterations, subroutine_params, events, collector_params, population_params = build_params()
    sim = Simulation(
        iterations=iterations,
        subroutine_params=subroutine_params,
        events=events,
        collector_params=collector_params,
        population_params=population_params,
    )
    sim.run()
    print("Wrote:", collector_params["data_dir"], "pop_stats/pop_statistics.txt")

if __name__ == "__main__":
    main()