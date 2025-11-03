#!/usr/bin/env python3
"""Test the highlight_differences_html function with mock data."""

import os
import tempfile
from component_differences import highlight_differences_html


def test_html_generation():
  """Test that HTML generation works with sample data."""

  # Create mock lexicons
  # Format: each lexicon is a list of (forms, endings) tuples
  centroid_lexicons = [
      # Agent 0
      [
          (["walk"], ["s"]),
          (["talk"], ["ing"]),
          (["run"], ["s"]),
          (["jump"], ["ed"]),
          (["sleep"], ["ing"]),
      ],
      # Agent 1
      [
          (["walk"], ["s"]),       # Same as agent 0
          (["speak"], ["ing"]),    # Different form
          (["run"], ["s"]),        # Same as agent 0
          (["leap"], ["ed"]),      # Different form
          (["sleep"], ["s"]),      # Different ending
      ],
      # Agent 2
      [
          (["walk"], ["s"]),       # Same as agent 0
          (["talk"], ["ing"]),     # Same as agent 0
          (["jog"], ["s"]),        # Different form
          (["jump"], ["ed"]),      # Same as agent 0
          (["rest"], ["ing"]),     # Different form
      ],
  ]

  centroid_agents = ["agent_0", "agent_1", "agent_2"]

  # Create temporary output file
  with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
    output_path = f.name

  try:
    # Generate HTML
    highlight_differences_html(centroid_lexicons, centroid_agents, output_path)

    # Verify file was created and has content
    assert os.path.exists(output_path), "HTML file was not created"

    with open(output_path, 'r') as f:
      content = f.read()

    # Check for expected content
    assert "<!DOCTYPE html>" in content, "Missing DOCTYPE"
    assert "Lexicon Differences Heatmap" in content, "Missing title"
    assert "agent_0" in content, "Missing agent_0"
    assert "agent_1" in content, "Missing agent_1"
    assert "agent_2" in content, "Missing agent_2"
    assert "Total Entries:" in content, "Missing stats"
    assert "rgb(" in content, "Missing color styling"

    print(f"✓ Test passed! HTML file generated at: {output_path}")
    print(f"  File size: {len(content)} bytes")
    print(f"  Open in browser to view: file://{output_path}")

    return output_path

  except Exception as e:
    # Clean up on error
    if os.path.exists(output_path):
      os.remove(output_path)
    raise e


if __name__ == "__main__":
  output_path = test_html_generation()
  print(f"\nTo view the test output, open this URL in your browser:")
  print(f"  file://{output_path}")
