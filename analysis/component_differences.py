import glob
import io
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sys

from absl import app
from absl import flags
from collections import defaultdict
from core.forms.utils import make_form, stem_and_affix
from distance import build_distance_matrix, diff
from lexicon_splitter import load_lexicon
from typing import Dict, Sequence, Tuple

float_max = sys.float_info.max


LEXICONS = flags.DEFINE_string("lexicons", None, "Glob of (final) lexicons")
OUTFILE = flags.DEFINE_string("outfile", None, "Output file")
HTML = flags.DEFINE_string(
  "html",
  None,
  "Output HTML file (overrides --outfile)",
)
PLOT_WINDOW = flags.DEFINE_integer(
  "plot_window",
  0,
  "If >0, display a plot of the inter-agent diffs, smoothed with this window",
)


def get_component_lexicons(
    path_glob: str
) -> Dict[int, Dict[str, Sequence[Tuple[str]]]]:
  component_lexicons = defaultdict(
    lambda: defaultdict(list[Tuple[str]])
  )
  for path in glob.glob(path_glob):
    agent = "_".join(path.split("/")[-1].split("_")[:2])
    entries = load_lexicon(path)
    for entry in entries:
      form_field = entry["forms"]
      dialect = entry["dialect_idx"]
      component = entry["component_idx"]
      forms = [stem_and_affix(f)[0] for f in form_field.split()]
      endings = entry["endings"].split(", ")
      agent_key = f"{agent}/{dialect}/{component}"
      component_lexicons[component][agent_key].append((forms, endings))
  return component_lexicons


def build_distance_matrices(
    component_lexicons: Dict[int, Dict[str, Sequence[Tuple[str]]]],
) -> Dict[int, Tuple[np.array, Sequence[str]]]:
  component_distances = defaultdict(Tuple[np.array, Sequence[str]])
  for component in component_lexicons:
    lexicons = component_lexicons[component]
    mat, agents = build_distance_matrix(lexicons, levenshtein=True)
    component_distances[component] = mat, agents
  return component_distances


def find_centroids(
    component_distances: Dict[int, Tuple[np.array, Sequence[str]]]
) -> Dict[int, int]:
  centroids = {}
  for component in component_distances:
    distances, agents = component_distances[component]
    n = len(agents)
    min_sum = float_max
    centroid = -1
    for i, _ in enumerate(agents):
      # Find the agent whose forms overall are the closest to all the
      # other agents in the component.
      sum_ = np.sum([distances[i, j] for j in range(n) if i != j])
      if sum_ < min_sum:
        min_sum = sum_
        centroid = i
    centroids[component] = i
  return centroids


def compute_centroid_lexicons(
    centroids: Dict[int, int],
    component_distances: Dict[int, Tuple[np.array, Sequence[str]]],
    component_lexicons: Dict[int, Dict[str, Sequence[Tuple[str]]]],
) -> Tuple[Sequence[Dict[str, str]], Sequence[str]]:
  lexicons = []
  centroid_agents = []
  for component in centroids:
    centroid_agent_idx = centroids[component]
    agents = component_distances[component][1]
    centroid_agent = agents[centroid_agent_idx]
    lexicons.append(component_lexicons[component][centroid_agent])
    centroid_agents.append(centroid_agent)
  return lexicons, centroid_agents


def plot_smoothed_diffs(diffs: Sequence[int], window: int=20) -> None:
  diffs = np.array(diffs)
  ndiffs = []
  for i in range(len(diffs)):
    next_i = i + window
    ndiffs.append(float(np.mean(diffs[i:next_i])))
    i = next_i
  plt.plot(ndiffs)
  plt.show()


def highlight_differences(
    centroid_lexicons: Sequence[Dict[str, str]],
    centroid_agents: Sequence[str],
    f: io.FileIO=sys.stdout,
) -> None:
  v = len(centroid_lexicons[0])
  na = len(centroid_lexicons)
  diffs = []
  for i in range(v):
    d = 0
    for a1 in range(na - 1):
      for a2 in range(a1 + 1, na):
        # forms, endings
        f1, e1 = centroid_lexicons[a1][i]
        f2, e2 = centroid_lexicons[a2][i]
        d += diff(f1, f2, levenshtein=True) + diff(e1, e2, levenshtein=True)
    diffs.append(d)

  def build_agent_forms(forms, endings):
    return " ".join([make_form(f, e) for (f, e) in zip(forms, endings)])

  print("Diff\t" + "\t".join(centroid_agents), file=f)
  for i in range(v):
    d = diffs[i]
    agent_forms = [
      build_agent_forms(*centroid_lexicons[a][i]) for a in range(na)
    ]
    agent_forms = "\t".join(agent_forms)
    print(f"{d:0.2f}\t{agent_forms}", file=f)

  if PLOT_WINDOW.value > 0:
    plot_smoothed_diffs(diffs, window=PLOT_WINDOW.value)


def highlight_differences_html(
    centroid_lexicons: Sequence[Dict[str, str]],
    centroid_agents: Sequence[str],
    output_path: str,
) -> None:
  """Generate an HTML visualization of lexicon differences with heatmap coloring.

  Args:
    centroid_lexicons: Sequence of lexicons (one per agent), where each lexicon
                       is a list of (forms, endings) tuples.
    centroid_agents: Sequence of agent identifiers (column headers).
    output_path: Path to write the HTML file.
  """
  v = len(centroid_lexicons[0])
  na = len(centroid_lexicons)

  # Compute differences for each lexical entry
  diffs = []
  for i in range(v):
    d = 0
    for a1 in range(na - 1):
      for a2 in range(a1 + 1, na):
        f1, e1 = centroid_lexicons[a1][i]
        f2, e2 = centroid_lexicons[a2][i]
        d += diff(f1, f2, levenshtein=True) + diff(e1, e2, levenshtein=True)
    diffs.append(d)

  def build_agent_forms(forms, endings):
    return " ".join([make_form(f, e) for (f, e) in zip(forms, endings)])

  # Normalize differences to [0, 1] for color mapping
  max_diff = max(diffs) if diffs else 1.0
  min_diff = min(diffs) if diffs else 0.0
  diff_range = max_diff - min_diff if max_diff > min_diff else 1.0

  # Use matplotlib's colormap for heatmap colors
  cmap = plt.cm.YlOrRd  # Yellow-Orange-Red colormap

  # Build HTML content
  html_parts = []
  html_parts.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Lexicon Differences Heatmap</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #333;
            text-align: center;
        }}
        .info {{
            text-align: center;
            margin-bottom: 20px;
            color: #666;
        }}
        .legend {{
            text-align: center;
            margin: 20px auto;
            padding: 15px;
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            max-width: 600px;
        }}
        .legend-title {{
            font-weight: bold;
            margin-bottom: 10px;
        }}
        .legend-gradient {{
            height: 30px;
            background: linear-gradient(to right,
                rgb(255, 255, 204),
                rgb(255, 237, 160),
                rgb(254, 217, 118),
                rgb(254, 178, 76),
                rgb(253, 141, 60),
                rgb(252, 78, 42),
                rgb(227, 26, 28),
                rgb(177, 0, 38));
            border-radius: 4px;
            margin: 10px 0;
        }}
        .legend-labels {{
            display: flex;
            justify-content: space-between;
            font-size: 0.9em;
        }}
        .container {{
            max-width: 100%;
            overflow-x: auto;
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }}
        th {{
            background-color: #2c3e50;
            color: white;
            padding: 12px 8px;
            text-align: left;
            position: sticky;
            top: 0;
            z-index: 10;
            font-weight: 600;
        }}
        th:first-child {{
            text-align: center;
            width: 80px;
        }}
        td {{
            padding: 10px 8px;
            border-bottom: 1px solid #ecf0f1;
        }}
        td:first-child {{
            text-align: center;
            font-weight: bold;
            font-family: monospace;
            font-size: 13px;
        }}
        tr:hover td {{
            background-color: rgba(52, 152, 219, 0.1);
        }}
        .form-cell {{
            font-family: 'Courier New', monospace;
            white-space: nowrap;
        }}
        .stats {{
            margin-top: 20px;
            padding: 15px;
            background: #ecf0f1;
            border-radius: 8px;
            text-align: center;
        }}
        .stats-item {{
            display: inline-block;
            margin: 0 20px;
            font-size: 0.95em;
        }}
        .stats-label {{
            font-weight: bold;
            color: #2c3e50;
        }}
        .stats-value {{
            color: #e74c3c;
            font-family: monospace;
        }}
    </style>
</head>
<body>
    <h1>Lexicon Differences Heatmap</h1>
    <div class="info">
        Comparison of lexical forms across agents, colored by divergence level
    </div>

    <div class="legend">
        <div class="legend-title">Divergence Scale</div>
        <div class="legend-gradient"></div>
        <div class="legend-labels">
            <span>Identical (0.0)</span>
            <span>Highly Divergent (≥{max_diff:.2f})</span>
        </div>
    </div>

    <div class="container">
        <table>
            <thead>
                <tr>
                    <th>Distance</th>
""")

  # Add column headers for agents
  for agent in centroid_agents:
    html_parts.append(f"                    <th>{agent}</th>\n")

  html_parts.append("""                </tr>
            </thead>
            <tbody>
""")

  # Add data rows with heatmap coloring
  for i in range(v):
    d = diffs[i]

    # Normalize difference to [0, 1] for colormap
    normalized_diff = (d - min_diff) / diff_range if diff_range > 0 else 0

    # Get RGB color from colormap
    rgba = cmap(normalized_diff)
    rgb_color = f"rgb({int(rgba[0]*255)}, {int(rgba[1]*255)}, {int(rgba[2]*255)})"

    # Determine text color (dark for light backgrounds, light for dark backgrounds)
    # Using luminance calculation
    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    text_color = "#000000" if luminance > 0.5 else "#ffffff"

    html_parts.append(f'                <tr style="background-color: {rgb_color}; color: {text_color};">\n')
    html_parts.append(f'                    <td>{d:.2f}</td>\n')

    # Add form cells for each agent
    for a in range(na):
      forms, endings = centroid_lexicons[a][i]
      agent_forms = build_agent_forms(forms, endings)
      html_parts.append(f'                    <td class="form-cell">{agent_forms}</td>\n')

    html_parts.append('                </tr>\n')

  html_parts.append(f"""            </tbody>
        </table>
    </div>

    <div class="stats">
        <div class="stats-item">
            <span class="stats-label">Total Entries:</span>
            <span class="stats-value">{v}</span>
        </div>
        <div class="stats-item">
            <span class="stats-label">Min Divergence:</span>
            <span class="stats-value">{min_diff:.2f}</span>
        </div>
        <div class="stats-item">
            <span class="stats-label">Max Divergence:</span>
            <span class="stats-value">{max_diff:.2f}</span>
        </div>
        <div class="stats-item">
            <span class="stats-label">Mean Divergence:</span>
            <span class="stats-value">{np.mean(diffs) if diffs else 0.0:.2f}</span>
        </div>
    </div>
</body>
</html>
""")

  # Write HTML to file
  with open(output_path, 'w', encoding='utf-8') as f:
    f.write(''.join(html_parts))

  if PLOT_WINDOW.value > 0:
    plot_smoothed_diffs(diffs, window=PLOT_WINDOW.value)


def main(unused_argv):
  component_lexicons = get_component_lexicons(LEXICONS.value)
  component_distances = build_distance_matrices(component_lexicons)
  centroids = find_centroids(component_distances)
  centroid_lexicons, centroid_agents = compute_centroid_lexicons(
    centroids,
    component_distances,
    component_lexicons,
  )
  if HTML.value:
    highlight_differences_html(centroid_lexicons, centroid_agents, HTML.value)
    return
  f = open(OUTFILE.value, "w") if OUTFILE.value else sys.stdout
  highlight_differences(centroid_lexicons, centroid_agents, f)



if __name__ == "__main__":
  flags.mark_flag_as_required("lexicons")
  app.run(main)
