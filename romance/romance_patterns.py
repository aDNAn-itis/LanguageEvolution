import csv
import glob

from absl import app
from absl import flags
from collections import defaultdict


def read_lexicon(path):
  with open(path) as fp:
    reader = csv.reader(fp, delimiter="\t", quotechar='"')
    return [r for r in reader]


ALTER = [
  "ambul/1", "impart/3a", "praesāg/3a", "ērud/3a",
  "farc/3a", "ōrd/3a", "barr/3a", "grunn/3a",
  "larg/3a", "flōr/3a", "disquīr/3",
]


def find_patterns(base):

  def isk(root):
    return root != "ambul/1"

  def has_isk(stem):
    return stem.endswith("isk") or stem.endswith("iʃ")

  paths = f"data/{base}/outputs/agent_stats/lexicons/agent_*_*_lexicon.txt"
  iters = set()
  for path in glob.glob(paths):
    iters.add(int(path.split("_")[-2]))
  iters = sorted(iters)
  for i in iters:
    if i < 3:
      continue
    paths = (
      f"data/{base}/outputs/agent_stats/lexicons/agent_*_{i:02}_lexicon.txt"
    )
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for path in glob.glob(paths):
      lexicon = read_lexicon(path)
      for row in lexicon:
        root = row[5]
        branch = int(row[-1])
        branch = "French" if branch == 0 else "Italian"
        if root in ALTER:
          stems = [s.split("+")[0] for s in row[6].split()]
          if isk(root):
            stems = ["i" if has_isk(s) else "0" for s in stems]
          else:
            stems = [s[0] for s in stems]
          stems = "".join(stems)
          if stems in ["vvvaavaaaaaa", "iii00i000000"]:
            stems = f"R_{stems}"
          stats[branch][root][stems] += 1
    for branch in stats:
      for root in stats[branch]:
        print("*" * 80)
        variants = []
        for stems in sorted(
            stats[branch][root],
            key=lambda x: stats[branch][root][x],
            reverse=True,
        ):
          cnt = stats[branch][root][stems]
          variants.append(f"{cnt}: {stems}")
        variants = ", ".join(variants)
        tag = ""
        if isk(root):
          tag = "/isk"
        pos = "\t"
        if i == iters[-1]:
          pos = "FINAL\t"
        print(f"{pos}{i}\t{root}{tag}\t{variants}\t{branch}")


BASE = flags.DEFINE_string("base", None, "Base experiment")


def main(unused_argv):
  find_patterns(BASE.value)


if __name__ == "__main__":
  flags.mark_flag_as_required("base")
  app.run(main)
