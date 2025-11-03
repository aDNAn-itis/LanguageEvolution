#!/usr/bin/env python3
"""Generate an example HTML heatmap with varied divergence levels."""

from component_differences import highlight_differences_html


def main():
  """Create a sample heatmap showing different divergence levels."""

  # Create mock lexicons with varying degrees of divergence
  # Format: each lexicon is a list of (forms, endings) tuples
  centroid_lexicons = [
      # Agent 0 (Component A)
      [
          (["walk"], ["s"]),           # Distance ~0: identical
          (["talk", "speak"], ["ing"]), # Distance ~1: one difference
          (["run", "jog"], ["s"]),      # Distance ~2: two differences
          (["jump"], ["ed"]),          # Distance ~0: identical
          (["sleep", "rest"], ["ing"]), # Distance ~2: both different
          (["eat"], ["s"]),            # Distance ~1: one difference
          (["drink"], ["ing"]),        # Distance ~0: identical
          (["think"], ["s"]),          # Distance ~1: ending different
          (["work", "toil"], ["ed"]),   # Distance ~2: form different
          (["play"], ["s"]),           # Distance ~3: all different
      ],
      # Agent 1 (Component A)
      [
          (["walk"], ["s"]),           # Same
          (["speak"], ["ing"]),        # Different form
          (["sprint", "dash"], ["s"]), # Different forms
          (["jump"], ["ed"]),          # Same
          (["nap", "doze"], ["ing"]),  # Different forms
          (["eat"], ["ing"]),          # Different ending
          (["drink"], ["ing"]),        # Same
          (["think"], ["ing"]),        # Different ending
          (["labor", "strive"], ["ed"]), # Different forms
          (["dance", "skip"], ["ing"]), # Different forms and ending
      ],
      # Agent 2 (Component B)
      [
          (["walk"], ["s"]),           # Same
          (["talk"], ["ing"]),         # Same as agent 0
          (["sprint"], ["s"]),         # Different from agent 0
          (["jump"], ["ed"]),          # Same
          (["sleep"], ["ing"]),        # Different from agent 1
          (["consume"], ["s"]),        # Different from both
          (["drink"], ["ing"]),        # Same
          (["think"], ["ed"]),         # Different ending
          (["work"], ["ed"]),          # Same as agent 0
          (["perform", "act"], ["s"]), # Different from both
      ],
  ]

  centroid_agents = [
      "Agent_0/Dialect_0/Component_0",
      "Agent_1/Dialect_1/Component_0",
      "Agent_2/Dialect_2/Component_1"
  ]

  output_path = "analysis/example_heatmap.html"

  print(f"Generating example HTML heatmap: {output_path}")
  highlight_differences_html(centroid_lexicons, centroid_agents, output_path)

  print(f"\n✓ Success! HTML heatmap generated.")
  print(f"\nOpen the file in your browser:")
  print(f"  file://{output_path}")
  print(f"\nOr run:")
  print(f"  open {output_path}")


if __name__ == "__main__":
  main()
