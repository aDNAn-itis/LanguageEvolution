from core.simulation import Simulation

def main():
    events = {
        5: [{"type": "split", "params": {"num_components": 2, "within_kind": "keep"}}],
        15: [{"type": "merge", "params": {"strategy": "random_pairs"}}],
    }
    sim = Simulation(
        iterations=20,
        subroutine_params={"kind": "phased"},
        events=events,
        collector_params={
            "log_frequency": 5,
            "data_dir": "data/minimal_events",
            "overwrite_output_dir": True,
            "agent_stats": {"detailed_stats": False, "lexicons": False, "images": False, "signatures": False},
            "pop_stats": {"write_timeseries": True, "morph_frames": False, "signature_prevalence": False, "network_frames": False},
            "summary_stats": {"finalise_plots": False, "gifs": {"build_during_run": False, "build_at_end": False}},
        },
        population_params={
            "num_agents": 12,
            "utterance_length": 20,
            "agent_params": {
                "adoption_params": {"method": "bernoulli", "p": 0.02},
                "lexicon_update_params": {"steps": [{"compression": {"method": "drastic"}}], "schedule": {"k": 0}},
            },
            "network_params": {"kind": "scale_free", "kind_params": {"m": 1}, "seed": 5},
            "language_params": {
                "stems": {"template": "CVC", "other_templates": [], "count": 40},
                "affixes": {"template": "VC", "count": 6},
                "phonology": {"rules": []},
                "dialects": 1,
                "dialect_different_stems": 0,
                "dialect_different_affixes": 0,
            },
            "seed": 77,
        },
    )
    sim.run()
    print("Events demo written to data/minimal_events")

if __name__ == "__main__":
    main()