import csv
import glob
import os


from absl import app
from absl import flags

PLOT = flags.DEFINE_bool("plot", True, "Plot the output")
VIEW_PLOT = flags.DEFINE_bool("view_plot", True, "View the plot")


def compute_ka_stats(pattern, step, event, fp):
  VOWELS = "aeiouàèìòùáéíóúǎěĕǐǒǔwy"

  print(f"Processing {pattern} ... ")
  alt_pattern = pattern.replace("lexicons", "detailed_stats")
  alt_pattern = "/".join(alt_pattern.split("/")[:-1])
  alt_pattern = f"{alt_pattern}/*.txt"
  seeded = set()
  paths = glob.glob(alt_pattern)
  if not paths:
    return
  for path in paths:
    with open(path) as ifp:
      if "Cascade: Nominative -ka" in ifp.read():
        agent = path.split("/")[-1].split(".")[0].split("_")[1]
        seeded.add(int(agent))
  cond = "usw=true" if "usw-true" in pattern else "usw=false"
  all_nvowels = 0
  all_nka = 0

  def get_agent(path):
    agent = path.split("/")[-1].split("_")[1]
    return int(agent)

  paths = glob.glob(pattern)
  if not paths:
    return
  fp.write(f"Tick:\t{step}\n")
  if event:
    fp.write(f"Event:\t{event}\n")
  for path in sorted(paths, key=lambda p: get_agent(p)):
    agent = get_agent(path)
    nvowels = 0
    nka = 0
    with open(path) as ifp:
      reader = csv.reader(ifp, delimiter="\t", quotechar='"')
      for row in reader:
        base = row[5]
        form = row[6]
        if base[-1] in VOWELS:
          nvowels += 1
          all_nvowels += 1
          if form.endswith("+ka"):
            nka += 1
            all_nka += 1
    tag = "*" if agent in seeded else " "
    fp.write(f"Agent {tag}{agent}\t{nka / nvowels:0.2f}\n")
  fp.write(f"Mean:\t{all_nka / all_nvowels:0.2f}\n")
  fp.write("-" * 80 + "\n")


PARS = {}
with open("korean/.pars") as fp:
  for line in fp:
    var, val = line.strip().split("=")
    PARS[var] = val

EVENTS = [
  (1, "Nominative -i"),
  (5, "Nominative -ka"),
  (int(PARS["FIRST_TREE"]), "Tree: I-final, V-final, C-final"),
  (int(PARS["SECOND_TREE"]), "Tree: V-final, C-final"),
]


def find_event(step):
  events = []
  for (i, e) in EVENTS:
    if step > i:
      events.append(e)
  if not events:
    return ""
  return events[-1]


def main(unused_argv):
  # From korean/run_templ_2.yml:
  seen_events = set()
  AP = PARS["ADOPTION_PROB"]
  CP = PARS["CHANGE_PROB"]
  NO = PARS["NOVELTY"]
  base = (
    f"korean_2_usw-false_count-400_nutts-400_ap-{AP}_cp-{CP}_no-{NO}"
  )
  PLOTDIR = "korean/plots"
  os.makedirs(PLOTDIR, exist_ok=True)
  ofile = f"{PLOTDIR}/{base}.txt"

  with open(ofile, "w") as fp:
    for step in range(1, 2002, 1):
      event = find_event(step)
      if event in seen_events:
        event = ""
      seen_events.add(event)
      step = str(step)
      step = f"0{step}" if len(step) == 1 else step
      path = (
        f"data/{base}/outputs/agent_stats/lexicons/agent_*_{step}_*.txt"
      )
      compute_ka_stats(path, step, event, fp)

  if PLOT.value == True:
    cmd = (
      f"python3 korean/plot_ka_stats.py --input={ofile}"
    )
    os.system(cmd)
  if VIEW_PLOT.value == True:
    cmd = f"open {ofile.replace('.txt', '.pdf')}"
    os.system(cmd)


if __name__ == "__main__":
  app.run(main)
