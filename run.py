import yaml, json, argparse
from core.population import PopulationConfig             # for structured typing
from core.simulation import Simulation, SimulationConfig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", help="YAML/JSON file with SimulationConfig")
    args = ap.parse_args()

    cfg_dict = yaml.safe_load(open(args.cfg))
    sim_cfg = SimulationConfig(**cfg_dict)           # dataclass unpack
    sim = Simulation(sim_cfg)
    df = sim.run()
    df.to_csv("metrics.csv", index=False)
    print("Done → metrics.csv")

if __name__ == "__main__":
    main()