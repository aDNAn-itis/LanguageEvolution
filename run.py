import argparse
import logging
import yaml

from core import builder


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")


def main():
    parser = argparse.ArgumentParser(description="Language evolution simulation runner")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    population, scheduler, metrics, outdir = builder.build(cfg)

    logging.info("Starting simulation; results will be written to %s", outdir)
    for step in scheduler:
        logging.info("Iteration %d", step)
        # Interaction phase
        population.converse()

        # Record metrics after interaction
        for m in metrics:
            m.log(population, step, outdir)

    logging.info("Simulation completed.")


if __name__ == "__main__":
    main()

