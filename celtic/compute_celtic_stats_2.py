import csv
import glob
import os

from absl import app
from absl import flags
from collections import defaultdict

DATA = [
  # Runs used in the paper
  "celtic_run_templ_2_161_balanced_400_0.2_0.2_no-0.6_degree_high",
  "celtic_run_templ_2_161_biased_400_0.2_0.2_no-0.6_degree_high",
]

EXPERIMENTS = flags.DEFINE_list(
  "experiments",
  DATA,
  "Experiment directories under data",
)


# Component assignments are defined in run_templ.yml
COMPONENTS = {
  0: "brythonic",
  1: "goidelic",
}

# Changes introduced in run_templ_2.yml
# TODO: Read this from the YAML!!!
CHANGES = {
  5: "Proto-Celtic",
  11: ["Brythonic-Generic", "Goidelic-Generic"],
  12: "Insular-Celtic",
  15: ["Brythonic", "Goidelic"],
  100: "Apocope",
}


def get_agent_assignments(experiment):
  final_tick = -1
  for path in glob.glob(
      f"data/{experiment}/outputs/agent_stats/lexicons/*.txt"
  ):
    num = int(path.split("/")[-1].split("_")[2])
    if num > final_tick:
      final_tick = num
  assignments = defaultdict(list)
  for path in glob.glob(
      f"data/{experiment}/outputs/agent_stats/lexicons/"
      f"agent_*_{final_tick}_lexicon.txt"
  ):
    agent = int(path.split("/")[-1].split("_")[1])
    firstline = open(path).readlines()[0]
    component = COMPONENTS[int(firstline.split()[-1])]
    assignments[component].append(agent)
  return assignments, final_tick


def get_cascades(experiment):
  agent_cascades = {}
  for path in glob.glob(
      f"data/{experiment}/outputs/agent_stats/detailed_stats/agent_*.txt"
  ):
    agent = int(path.split("_")[-1].split(".")[0])
    cascades = []
    for line in open(path).readlines():
      if "<Cascade:" in line:
        cascade = line.split()[3].replace(">):", "").strip()
        if not cascade:
          continue
        if cascade in cascades:
          continue
        cascades.append(cascade)
    agent_cascades[agent] = cascades
  return agent_cascades


def catalog_changes(assignments, tick, cascades, experiment, ofp):
  mutations = defaultdict(lambda: defaultdict(int))
  total = defaultdict(lambda: defaultdict(int))
  agent_stats = defaultdict(lambda: defaultdict(int))
  for path in glob.glob(
      f"data/{experiment}/outputs/agent_stats/lexicons/"
      f"agent_*_{tick}_lexicon.txt"
  ):
    agent = int(path.split("/")[-1].split("_")[1])
    component = ""
    for c in assignments:
      if agent in assignments[c]:
        component = c
        break
    per_agent_stats = defaultdict(lambda: defaultdict(int))
    with open(path) as fp:
      reader = csv.reader(fp, delimiter="\t", quotechar='"')
      for row in reader:
        tag = row[5].split("/")[-1]
        adjectives = [f.split("#")[-1] for f in row[6].split()]
        lenitions = ["%" in a[:2] for a in adjectives]
        total[component][tag] += len(adjectives)
        mutations[component][tag] += sum(lenitions)
        if sum(lenitions):
          per_agent_stats[component][tag] = 1
    for component in per_agent_stats:
      for tag in per_agent_stats[component]:
        agent_stats[component][tag] += per_agent_stats[component][tag]
  for component in mutations:
    for tag in mutations[component]:
      rat = mutations[component][tag] / total[component][tag]
      astats = agent_stats[component][tag] / len(assignments[component])
      ofp.write(
        f"{tick},{component},{tag},{rat:0.2f},{astats:0.2f}\n"
      )


def main(unused_argv):
  os.makedirs("celtic/plots", exist_ok=True)
  hdr = "Tick,Component,Tag,Ratio,Prop. Agents"
  for experiment in EXPERIMENTS.value:
    assignments, final_tick = get_agent_assignments(experiment)
    cascades = get_cascades(experiment)
    print(experiment)
    with open(f"celtic/plots/{experiment}.csv", "w") as ofp:
      ofp.write(f"{hdr}\n")
      for tick in range(final_tick + 1):
        catalog_changes(assignments, tick, cascades, experiment, ofp)


if __name__ == "__main__":
  app.run(main)
