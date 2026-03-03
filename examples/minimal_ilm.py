from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.simulation import Simulation

def main():
    iterations = 30
    scheduler_params = {"kind": "sync"}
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
        "mentorship": {"mode": "one_to_one", "k": 1, "seed": 7},
        "network": {"persistence": "persistent"},
    }

    population_params = {
        "num_agents": 10,
        "utterance_length": 20,
        "agent_params": {
            "adoption_params": {"method": "bernoulli", "p": 0.02},
            "compression_params": {"method": "drastic", "thresh": 0.9},
            "contact_policy_params": {"method": "broadcast"},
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
        scheduler_params=scheduler_params,
        events=events,
        collector_params=collector_params,
        population_params=population_params,
        ilm_params=ilm_params,
    )
    sim.run()
    print("ILM time series written to:", collector_params["data_dir"])

if __name__ == "__main__":
    main()
