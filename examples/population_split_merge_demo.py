from core.simulation import Simulation


def main():
    # Non-trivial sequence of network events mirroring the YAML:
    # - early trifold split preserving intra-group edges
    # - merge via chain (minimal bridges)
    # - re-split into three with intra-group rewiring (log-normal) and balanced partition
    # - merge via chain
    # - brief bipartition using ER within-group rewiring
    # - final merge using SBM with low cross probability
    events = {
        5: [
            {
                "type": "split",
                "params": {
                    "num_components": 3,
                    "within_kind": "keep",
                    "partition_method": "preserve_structure",
                    "seed": 101,
                },
            }
        ],
        12: [
            {"type": "merge", "params": {"strategy": "chain", "seed": 250}},
        ],
        15: [
            {
                "type": "split",
                "params": {
                    "num_components": 3,
                    "within_kind": "log_normal",
                    "kind_params": {"mu": 1.0, "sigma": 0.6},
                    "partition_method": "random",
                    "seed": 202,
                },
            }
        ],
        22: [
            {"type": "merge", "params": {"strategy": "chain", "seed": 303}},
        ],
        26: [
            {
                "type": "split",
                "params": {
                    "num_components": 2,
                    "within_kind": "erdos_renyi",
                    "kind_params": {"p": 0.15},
                    "partition_method": "preserve_structure",
                    "seed": 404,
                },
            }
        ],
        30: [
            {
                "type": "merge",
                "params": {"strategy": "sbm", "p_cross": 0.05, "seed": 505},
            }
        ],
    }

    sim = Simulation(
        iterations=32,
        scheduler_params={"kind": "sync", "update_mode": "barrier"},
        events=events,
        collector_params={
            "log_frequency": 1,
            "data_dir": "population_split_merge",
            "overwrite_output_dir": True,
            "agent_stats": {
                "detailed_stats": True,
                "lexicons": False,
                "images": False,
                "signatures": True,
            },
            "pop_stats": {
                "write_timeseries": True,
                "morph_frames": True,
                "signature_prevalence": True,
                "network_frames": True,
            },
            "summary_stats": {
                "finalise_plots": True,
                "gifs": {"build_during_run": False, "build_at_end": True},
            },
        },
        population_params={
            "num_agents": 24,
            "utterance_length": 50,
            "agent_params": {
                "adoption_params": {"method": "bernoulli", "p": 0.03},
                "lexicon_update_params": {
                    "steps": [
                        {"induction": {"method": "tree", "params": {"prob": 8e-5, "criterion": "log_loss"}}},
                        {"compression": {"method": "drastic", "params": {"thresh": 0.7}}},
                    ],
                    "schedule": {"k": 10, "repeat": False, "stages": [
                        {"run": ["induction"]},
                        {"run": ["compression"]},
                    ]},
                },
            },
            "network_params": {"kind": "scale_free", "kind_params": {"m": 1}, "seed": 17},
            "language_params": {
                "stems": {
                    "template": "S_CVCCVCj",
                    "other_templates": ["S_V", "S_CVC", "S_CVCCV"],
                    "count": 400,
                },
                "affixes": {"template": "S_CVC", "count": 8},
                "phonology": {"rules": ["Deaccent", "Fronting", "Fortition"]},
                "dialects": 4,
                "dialect_different_stems": 40,
                "dialect_different_affixes": 0,
            },
            "seed": 23,
        },
    )

    sim.run()
    print("Population split/merge demo complete. Outputs under data/population_split_merge")


if __name__ == "__main__":
    main()


