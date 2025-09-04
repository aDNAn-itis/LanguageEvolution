from core.simulation import Simulation

def main():
    iterations = 30
    subroutine_params = {"kind": "phased"}
    events = {}

    collector_params = {
        "log_frequency": 10,
        "data_dir": "data/minimal_ilm",
        "overwrite_output_dir": True,
        "agent_stats": {"detailed_stats": False, "lexicons": False, "images": False, "signatures": False},
        "pop_stats": {"write_timeseries": True, "morph_frames": False, "signature_prevalence": False, "network_frames": False},
        "summary_stats": {"finalise_plots": False, "gifs": {"build_during_run": False, "build_at_end": False}},
    }

    ilm_params = {
        "ticks_per_generation": 5,
        "utterances": 20,
        "learners": {
            "adoption_policy": {"method": "cumulative", "combine": "argmax", "weight": "uniform", "window": "per_tick"},
            "lexicon_update": {
                "steps": [{"induction": {"method": "tree", "prob": 1e-3}}],
                "schedule": {"k": 0, "repeat": True, "stages": []},
            },
        },
        "mentorship": {"mode": "one_to_one", "k": 1, "require_anchor": True, "seed": 7},
        "network": {"persistence": "persistent"},
    }

    population_params = {
        "num_agents": 10,
        "utterance_length": 20,
        "agent_params": {
            "adoption_params": {"method": "bernoulli", "p": 0.02},
            "lexicon_update_params": {"steps": [{"compression": {"method": "drastic", "thresh": 0.9}}], "schedule": {"k": 0}},
        },
        "network_params": {"kind": "erdos_renyi", "kind_params": {"p": 0.2}, "seed": 11},
        "language_params": {
            "stems": {"template": "CVC", "other_templates": [], "count": 40},
            "affixes": {"template": "VC", "count": 6},
            "phonology": {"rules": []},
            "dialects": 1,
            "dialect_different_stems": 0,
            "dialect_different_affixes": 0,
        },
        "seed": 101,
    }

    sim = Simulation(
        iterations=iterations,
        subroutine_params=subroutine_params,
        events=events,
        collector_params=collector_params,
        population_params=population_params,
        ilm_params=ilm_params,
    )
    sim.run()
    print("ILM time series written to:", collector_params["data_dir"])

if __name__ == "__main__":
    main()