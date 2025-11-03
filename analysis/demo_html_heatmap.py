#!/usr/bin/env python3
"""Demo script showing how to use highlight_differences_html().

This script demonstrates how to call the new HTML heatmap visualization function.
It can be used as a template for generating HTML reports from simulation results.

Example usage:
  python analysis/demo_html_heatmap.py \
    --lexicons "data/my_run/agent_stats/agent_*_final_lexicon.txt" \
    --output output.html
"""

from absl import app
from absl import flags
from component_differences import (
    get_component_lexicons,
    build_distance_matrices,
    find_centroids,
    compute_centroid_lexicons,
    highlight_differences_html,
)

FLAGS = flags.FLAGS

flags.DEFINE_string("lexicons", None, "Glob pattern for lexicon files")
flags.DEFINE_string("output", "lexicon_heatmap.html", "Output HTML file path")


def main(unused_argv):
  """Generate HTML heatmap visualization of lexicon differences."""
  if not FLAGS.lexicons:
    print("Error: --lexicons flag is required")
    print("\nExample usage:")
    print('  python analysis/demo_html_heatmap.py \\')
    print('    --lexicons "data/my_run/agent_stats/agent_*_final_lexicon.txt" \\')
    print('    --output output.html')
    return

  print(f"Loading lexicons from: {FLAGS.lexicons}")
  component_lexicons = get_component_lexicons(FLAGS.lexicons)

  if not component_lexicons:
    print("Error: No lexicons found matching the pattern")
    return

  print(f"Found {len(component_lexicons)} component(s)")

  print("Building distance matrices...")
  component_distances = build_distance_matrices(component_lexicons)

  print("Finding centroids...")
  centroids = find_centroids(component_distances)

  print("Computing centroid lexicons...")
  centroid_lexicons, centroid_agents = compute_centroid_lexicons(
      centroids,
      component_distances,
      component_lexicons,
  )

  print(f"Generating HTML heatmap: {FLAGS.output}")
  highlight_differences_html(centroid_lexicons, centroid_agents, FLAGS.output)

  print(f"\nSuccess! Open {FLAGS.output} in your browser to view the visualization.")


if __name__ == "__main__":
  flags.mark_flag_as_required("lexicons")
  app.run(main)
