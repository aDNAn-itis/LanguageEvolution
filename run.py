import yaml, argparse
import random
import numpy as np
from core.simulation import Simulation
from core.utils import normalise_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", help="YAML/JSON file with SimulationConfig")
    args = ap.parse_args()

    cfg_dict = yaml.safe_load(open(args.cfg))
    cfg_dict = normalise_yaml(cfg_dict)

    # Set global seeds before constructing any random-dependent objects
    global_seed = cfg_dict.get("seed")
    if global_seed is not None:
        random.seed(global_seed)
        np.random.seed(global_seed)

    sim = Simulation(**cfg_dict)
    sim.run()


if __name__ == "__main__":
    main()
