import os

from absl import app
from absl import flags
from jinja2 import Template

SCRIPT = flags.DEFINE_string(
  "script",
  "romance/run.sh",
  "Script contents to run in paralllel",
)
NAME = flags.DEFINE_string(
  "name",
  "romance_simulation",
  "Name for the batch job",
)
LAUNCH = flags.DEFINE_bool(
  "launch",
  False,
  "Run the created script",
)
SBATCH_OUTPUT_DIR = flags.DEFINE_string(
  "sbatch_output_dir",
  "sbatch_output",
  "Output directory for sbatch logs",
)
OSCRIPT = flags.DEFINE_string(
  "oscript",
  "romance/run_batch.sh",
  "Name for the output script",
)
MAX_TASKS = flags.DEFINE_integer(
  "max_tasks",
  10,
  "Maximum number of tasks to spawn",
)

SBATCH_HDR = Template(

"""

#!/bin/bash
#SBATCH --job-name={{ name }}
#SBATCH --output={{ sbatch_output_dir }}/%x-%j.out
#SBATCH --partition=cpu
#SBATCH --ntasks={{ ntasks }}
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=120:00:00

""".strip()

)


def main(unused_argv):
  script_lines = []
  with open(SCRIPT.value) as fp:
    cmd = []
    for line in fp:
      if line.strip().startswith("#"):
        continue
      line = line.strip().strip("\\")
      if line.startswith("python"):
        if cmd:
          script_lines.append(" ".join(cmd))
        cmd = [line]
      else:
        cmd.append(line)
  if cmd:
    script_lines.append(" ".join(cmd))
  ntasks = MAX_TASKS.value
  hdr = SBATCH_HDR.render(
    name=NAME.value,
    sbatch_output_dir=SBATCH_OUTPUT_DIR.value,
    ntasks=ntasks,
  )
  with open(OSCRIPT.value, "w") as s:
    s.write(f"{hdr}\n")
    s.write("\n")
    i = 0
    j = ntasks
    while i < len(script_lines):
      for script in script_lines[i:j]:
        s.write(f"{script} &\n")
      s.write("wait\n")
      i = j
      j += ntasks
  os.chmod(OSCRIPT.value, 0o755)
  cmd = f"sbatch {OSCRIPT.value}"
  print(cmd)
  if LAUNCH.value:
    print("Running command")
    os.system(cmd)
  else:
    print("Run the above command manually")


if __name__ == "__main__":
   app.run(main)
