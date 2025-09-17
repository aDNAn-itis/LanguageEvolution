import argparse
import random
import numpy as np
from core.simulation import Simulation
from core.utils import build_merged_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", nargs="?", help="YAML/JSON file with SimulationConfig overrides")
    args = ap.parse_args()

    cfg_dict = build_merged_config(args.cfg)

    # Set global seeds before constructing any random-dependent objects
    global_seed = cfg_dict.get("seed")
    if global_seed is not None:
        random.seed(global_seed)
        np.random.seed(global_seed)

    sim = Simulation(**cfg_dict)
    sim.run()


if __name__ == "__main__":
    main()
