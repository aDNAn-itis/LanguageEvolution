# Analysis Tools

Post-simulation analysis utilities for the LanguageEvolution project.

## Overview

This directory contains tools for analyzing simulation outputs, particularly focusing on lexicon differences and population structure.

## Core Functions

### `component_differences.py`

Analyzes differences between lexicons across agents in different network components.

#### Main Functions

##### `highlight_differences()`
Prints a text table showing lexicon differences across agents, with distance scores.

**Usage:**
```bash
python analysis/component_differences.py \
  --lexicons "data/my_run/agent_stats/agent_*_final_lexicon.txt" \
  --outfile differences.txt
```

**Output:** Tab-separated text file with distance scores and lexical forms.

##### `highlight_differences_html()`
Generates an HTML visualization with heatmap coloring based on divergence levels.

**Features:**
- Color-coded rows using Yellow-Orange-Red heatmap
- Lighter colors (yellow) indicate identical or near-identical forms (distance ≈ 0)
- Darker/hotter colors (orange to red) indicate increasing divergence (distance >> 0)
- Responsive HTML table with sticky headers
- Summary statistics (min, max, mean divergence)
- Interactive hover effects

**Usage from Python:**
```python
from component_differences import (
    get_component_lexicons,
    build_distance_matrices,
    find_centroids,
    compute_centroid_lexicons,
    highlight_differences_html,
)

# Load lexicons
component_lexicons = get_component_lexicons("data/*/agent_*_lexicon.txt")

# Compute distances and centroids
component_distances = build_distance_matrices(component_lexicons)
centroids = find_centroids(component_distances)
centroid_lexicons, centroid_agents = compute_centroid_lexicons(
    centroids, component_distances, component_lexicons
)

# Generate HTML heatmap
highlight_differences_html(centroid_lexicons, centroid_agents, "output.html")
```

**Demo Script:**
```bash
python analysis/demo_html_heatmap.py \
  --lexicons "data/my_run/agent_stats/agent_*_final_lexicon.txt" \
  --output lexicon_heatmap.html
```

**Example:**
```bash
# Generate example visualization with mock data
python analysis/generate_example_heatmap.py
# Opens: analysis/example_heatmap.html
```

### `dendrogram.py`

Creates hierarchical clustering visualizations of population lexicons.

**Usage:**
```bash
python analysis/dendrogram.py \
  --lexicons "data/my_run/agent_stats/agent_*_final_lexicon.txt" \
  --output dendrogram.png
```

### `distance.py`

Computes distance matrices between agent lexicons.

**Key Functions:**
- `diff()`: Computes distance between two form sequences
- `build_distance_matrix()`: Creates full pairwise distance matrix
- `load_lexicons()`: Loads lexicons from file paths

### `probe_linguistic_differences.py`

Probes for specific linguistic feature differences across the population.

### `component_differences.py` - Component Analysis

Statistical analysis of differences between network components.

### `posthoc_prevalence.py`

Post-hoc analysis of morphological pattern prevalence over time.

## Utilities

### `lexicon_splitter.py`

Utility for loading and splitting lexicons by component or dialect.

**Function:**
- `load_lexicon(path)`: Parses lexicon files into structured data

## Output Formats

### Lexicon File Format
Expected input format from simulations:
```
forms: form1+suffix1 form2+suffix2 ...
dialect_idx: N
component_idx: M
endings: ending1, ending2, ...
```

### Distance Calculation
- **Fine-grained mode**: Counts number of different forms, normalized by paradigm size
- **Coarse mode**: Binary (0 if identical, 1 if any difference)

## Dependencies

Required packages:
- numpy
- matplotlib (for HTML colormap generation)
- scipy (for dendrograms)
- scikit-learn (for distance computations)
- absl-py (for command-line flags)

## Examples

### Generate HTML Heatmap from Simulation Output

```bash
# After running a simulation that produces lexicons in data/my_experiment/
python analysis/demo_html_heatmap.py \
  --lexicons "data/my_experiment/agent_stats/agent_*_final_lexicon.txt" \
  --output my_experiment_heatmap.html

# Open in browser
open my_experiment_heatmap.html
```

### View Example Heatmap

```bash
# Generate example with mock data
python analysis/generate_example_heatmap.py

# View the result
open analysis/example_heatmap.html
```

## Color Scale Reference

The HTML heatmap uses the matplotlib YlOrRd (Yellow-Orange-Red) colormap:

| Distance | Color | Interpretation |
|----------|-------|----------------|
| 0.0 | Light Yellow | Identical forms across agents |
| 0.0-1.0 | Yellow to Light Orange | Minor differences |
| 1.0-2.0 | Orange | Moderate divergence |
| 2.0-3.0 | Dark Orange to Red | High divergence |
| 3.0+ | Dark Red | Maximum divergence |

The scale automatically adjusts based on the actual range of distances in your data.
