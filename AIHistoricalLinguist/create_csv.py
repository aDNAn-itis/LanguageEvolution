"""Create a spreadsheet from a set of LLM outputs for the SAME example."""
import csv
import glob
import jsonlines

from absl import app
from absl import flags


CSV = flags.DEFINE_string("csv", None, "Output CSV.")
GLOB = flags.DEFINE_string("glob", None, "Glob of JSONL files.")


def main(unused_argv):
  prompt = ""
  hdr = ["-", "Prompt"]
  ratings = ["Rating", ""]
  evaluations = ["Evaluation"]
  for path in sorted(glob.glob(GLOB.value)):
    base = path.split("/")[-1].replace(".jsonl", "")
    with jsonlines.open(path) as reader:
      elts = [e for e in reader]
      rnd = elts[-1]["round"]
      rating = elts[-1]["rating"]
      evaluation = elts[-1]["evaluation"]
      if prompt:
        ## Disallows mixing of examples.
        assert prompt == elts[0]["user_prompt"]
      else:
        prompt = elts[0]["user_prompt"]
        evaluations.append(prompt)
      hdr.append(f"{base} (Round {rnd + 1})")
      ratings.append(rating)
      evaluations.append(evaluation)
  rows = [hdr, ratings, evaluations]
  with open(CSV.value, "w") as stream:
    writer = csv.writer(stream, delimiter=",", quotechar='"')
    writer.writerows(rows)


if __name__ == "__main__":
  flags.mark_flag_as_required("csv")
  flags.mark_flag_as_required("glob")
  app.run(main)
