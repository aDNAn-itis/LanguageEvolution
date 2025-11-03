# HTML Heatmap Visualization Feature

## Summary

Added `highlight_differences_html()` function to `component_differences.py` that generates visually enhanced HTML reports showing lexicon differences across agents with heatmap coloring.

## What Was Added

### Core Function: `highlight_differences_html()`

**Location:** `analysis/component_differences.py`

**Purpose:** Generate HTML visualization of lexicon differences with color-coded rows based on divergence levels.

**Signature:**
```python
def highlight_differences_html(
    centroid_lexicons: Sequence[Dict[str, str]],
    centroid_agents: Sequence[str],
    output_path: str,
) -> None
```

**Parameters:**
- `centroid_lexicons`: Sequence of lexicons (one per agent), where each lexicon is a list of (forms, endings) tuples
- `centroid_agents`: Sequence of agent identifiers (used as column headers)
- `output_path`: Path where HTML file will be written

### Key Features

1. **Heatmap Coloring**
   - Uses matplotlib's YlOrRd (Yellow-Orange-Red) colormap
   - Automatic scaling based on data range
   - Light yellow (cool) = identical/similar forms (distance ≈ 0)
   - Dark red (hot) = highly divergent forms (distance >> 0)

2. **Visual Design**
   - Clean, modern HTML/CSS styling
   - Responsive table layout with horizontal scrolling
   - Sticky header row for easy navigation
   - Hover effects for better readability
   - Monospace font for lexical forms
   - Automatic text color adjustment (dark/light) based on background

3. **Information Display**
   - Color-coded legend showing divergence scale
   - Summary statistics: total entries, min/max/mean divergence
   - Distance scores in leftmost column
   - Agent identifiers as column headers
   - Lexical forms in monospace for alignment

4. **Adaptive Text Color**
   - Automatically calculates luminance of background color
   - Uses dark text (#000000) on light backgrounds
   - Uses light text (#ffffff) on dark backgrounds
   - Ensures readability across the entire color scale

## Supporting Files

### Demo Script: `demo_html_heatmap.py`

Command-line tool for generating HTML heatmaps from simulation output.

**Usage:**
```bash
python analysis/demo_html_heatmap.py \
  --lexicons "data/my_run/agent_stats/agent_*_final_lexicon.txt" \
  --output lexicon_heatmap.html
```

### Example Generator: `generate_example_heatmap.py`

Creates an example heatmap with mock data to demonstrate features.

**Usage:**
```bash
python analysis/generate_example_heatmap.py
# Generates: analysis/example_heatmap.html
```

### Test Suite: `test_html_heatmap.py`

Unit test verifying HTML generation with assertions.

**Usage:**
```bash
python analysis/test_html_heatmap.py
```

### Documentation: `analysis/README.md`

Comprehensive documentation for all analysis tools, with detailed section on the HTML heatmap feature.

## Technical Details

### Distance Calculation

The function reuses the same distance computation as `highlight_differences()`:
- Compares all pairs of agents for each lexical entry
- Uses fine-grained diff: counts differing forms normalized by paradigm size
- Sums differences across both forms and endings
- Total distance = sum of all pairwise differences

### Color Mapping Algorithm

1. Compute all distances
2. Normalize to [0, 1] range: `(distance - min) / (max - min)`
3. Map to colormap: `plt.cm.YlOrRd(normalized_distance)`
4. Convert RGBA to RGB string for CSS
5. Calculate luminance for text color decision

### HTML Structure

```
html
├── head
│   ├── meta (charset, viewport)
│   ├── title
│   └── style (embedded CSS)
└── body
    ├── h1 (title)
    ├── .info (description)
    ├── .legend (color scale with gradient)
    ├── .container > table
    │   ├── thead (sticky headers)
    │   └── tbody (colored rows with data)
    └── .stats (summary statistics)
```

## Integration with Existing Code

The new function:
- ✓ Uses the same data structures as `highlight_differences()`
- ✓ Shares the same distance computation logic
- ✓ Works with existing pipeline functions (get_component_lexicons, build_distance_matrices, etc.)
- ✓ Maintains compatibility with current lexicon file formats
- ✓ Adds matplotlib as new dependency (already in requirements.txt)

## Example Output

```html
<!-- Color-coded table rows -->
<tr style="background-color: rgb(255, 255, 204); color: #000000;">
    <td>0.00</td>
    <td class="form-cell">walk+s</td>
    <td class="form-cell">walk+s</td>
    <td class="form-cell">walk+s</td>
</tr>
<tr style="background-color: rgb(254, 178, 76); color: #000000;">
    <td>2.33</td>
    <td class="form-cell">run+s jog+s</td>
    <td class="form-cell">sprint+s dash+s</td>
    <td class="form-cell">sprint+s</td>
</tr>
```

## Testing

Run all tests:
```bash
# Unit test with assertions
python analysis/test_html_heatmap.py

# Generate example visualization
python analysis/generate_example_heatmap.py

# Test with real simulation data (if available)
python analysis/demo_html_heatmap.py \
  --lexicons "data/*/agent_*_lexicon.txt" \
  --output test_output.html
```

## Dependencies

New imports added to `component_differences.py`:
```python
import matplotlib
import matplotlib.pyplot as plt
```

Note: matplotlib is already listed in `requirements.txt`, so no new dependencies need to be installed.

## Future Enhancements (Potential)

- Interactive sorting by clicking column headers
- Filtering rows by divergence threshold
- Export functionality (PNG, PDF)
- Comparison view (diff highlighting within cells)
- Time-series animation of lexicon evolution
- Customizable color schemes
- Side-by-side component comparison
