from pathlib import Path
from PIL import Image, ImageDraw
import re
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.lines as mlines
import networkx as nx
from typing import Dict, List, Iterable, Tuple, Optional


def _frame_index(p: Path) -> int:
    m = re.search(r"(\d+)$", p.stem)
    return int(m.group(1)) if m else 10**12  # non-numbered frames go last


def build_gif(
    src_dir: Path, pattern: str, out_path: Path, duration_ms: int = 400
) -> None:
    """Stitch images in src_dir matching pattern into a GIF at out_path.

    - Pads frames to the max width/height so sizes match
    - Overlays a simple t=<tick> label if a trailing number is found in the filename stem
    - duration_ms controls frame display time
    """
    frames = []
    max_w, max_h = 0, 0
    paths = sorted(src_dir.glob(pattern), key=_frame_index)
    for p in paths:
        with Image.open(p) as im:
            max_w = max(max_w, im.width)
            max_h = max(max_h, im.height)
    for p in paths:
        with Image.open(p) as im:
            frame = Image.new("RGB", (max_w, max_h), (255, 255, 255))
            frame.paste(im, (0, 0))
            m = re.search(r"(\d+)$", p.stem)
            t_str = m.group(1) if m else None
            if t_str is not None:
                draw = ImageDraw.Draw(frame)
                label = f"t={t_str}"
                pad = 4
                w, h = draw.textlength(label), 12
                box = (pad, pad, pad + int(w) + 6, pad + h + 6)
                draw.rectangle(box, fill=(0, 0, 0))
                draw.text((pad + 3, pad + 3), label, fill=(255, 255, 255))
            frames.append(frame)
    if len(frames) >= 1:
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=1,
        )


def build_gif_if_exists(
    src_dir: Path, pattern: str, out_path: Path, duration_ms: int = 400
) -> None:
    """Build a GIF only if matching frames exist; otherwise no-op."""
    if any(src_dir.glob(pattern)):
        build_gif(src_dir, pattern, out_path, duration_ms=duration_ms)


def plot_series(
    col_name: str,
    title: str,
    out_path: Path,
    col_idx: Dict[str, int],
    rows: List[List[str]],
) -> None:
    if col_name not in col_idx:
        return
    ticks = [int(r[col_idx["tick"]]) for r in rows]
    vals = [float(r[col_idx[col_name]]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    try:
        ax.plot(ticks, vals, marker="o", linewidth=2)
        ax.set_xlabel("tick")
        ax.set_ylabel(col_name)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_series_from_tsv(
    tsv_path: Path, col_name: str, title: str, out_path: Path
) -> None:
    """Convenience wrapper: read a wide TSV and plot a single column vs tick.

    Safely no-ops if the file or column is missing.
    """
    if not tsv_path.exists():
        return
    lines = tsv_path.read_text().splitlines()
    if not lines:
        return
    header = lines[0].split("\t")
    rows = [ln.split("\t") for ln in lines[1:] if ln.strip()]
    col_idx = {name: i for i, name in enumerate(header)}
    if col_name not in col_idx:
        return
    plot_series(col_name, title, out_path, col_idx, rows)


def plot_signature_s_curves(sig_ts_path: Path, summary_stats_dir: Path) -> None:
    if sig_ts_path.exists():
        lines = sig_ts_path.read_text().splitlines()
        if lines:
            header = lines[0].split("\t")
            rows = [ln.split("\t") for ln in lines[1:] if ln.strip()]
            col_idx = {name: i for i, name in enumerate(header)}
            ticks = [int(r[col_idx["tick"]]) for r in rows]
            fig, ax = plt.subplots(figsize=(9, 5))
            try:
                threshold = 0.05
                plotted_any = False
                for col in header[1:]:
                    vals = [
                        float(r[col_idx[col]]) if r[col_idx[col]] != "" else 0.0
                        for r in rows
                    ]
                    if max(vals) > threshold:
                        ax.plot(ticks, vals, linewidth=1.6, label=col)
                        plotted_any = True
                ax.set_xlabel("tick")
                ax.set_ylabel("proportion of agents (prevalence)")
                ax.set_title("Signature S-curves over time")
                ax.grid(True, alpha=0.3)
                if plotted_any:
                    ax.legend(
                        fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.02, 1.0)
                    )
                fig.tight_layout()
                fig.savefig(
                    summary_stats_dir / "signature_s_curves_prevalence.png",
                    bbox_inches="tight",
                )
            finally:
                plt.close(fig)


def plot_cell_variant_s_curves(
    tsv_path: Path,
    out_path: Path,
    cells: Optional[Iterable[Tuple[int, int]]] = None,
    min_peak: float = 0.05,
    max_series: int = 40,
) -> None:
    """Plot S-curves for per-cell surface form prevalence from a wide TSV.

    Parameters
    ----------
    tsv_path : Path
        Path to wide TSV produced by analysis.posthoc_prevalence
        (e.g. `cell_variant_prevalence_from_lexicons.tsv`). Columns are
        named as `(i,j):<form>`.
    out_path : Path
        Destination image path (PNG).
    cells : iterable of (i,j), optional
        Exact cells to plot. If provided, takes precedence over row/col.
    row : int, optional
        Plot all cells in this stem row i (all slots for stem i).
    col : int, optional
        Plot all cells in this slot column j (all stems for slot j).
    groups : iterable of iterables of (i,j), optional
        Grouped selections; each group is plotted with its constituent series.
    min_peak : float
        Minimum peak value to include a series (noise filtering).
    max_series : int
        Cap the number of plotted lines to avoid overcrowding.
    """
    if not tsv_path.exists():
        return
    lines = tsv_path.read_text().splitlines()
    if not lines:
        return
    header = lines[0].split("\t")
    rows = [ln.split("\t") for ln in lines[1:] if ln.strip()]
    col_idx = {name: i for i, name in enumerate(header)}
    ticks = [int(r[col_idx["tick"]]) for r in rows]

    # Build mapping from (i,j) -> list of column names "(i,j):form"
    cols_by_coord: Dict[Tuple[int, int], List[str]] = {}
    for c in header[1:]:
        if not c or c == "tick" or not c.startswith("("):
            continue
        coord, _form = c.split(":", 1)
        i_str, j_str = coord.strip("() ").split(",")
        i_val, j_val = int(i_str), int(j_str)
        cols_by_coord.setdefault((i_val, j_val), []).append(c)

    # Select coordinates to include
    selected_coords: set[Tuple[int, int]]
    if cells is not None:
        selected_coords = set(cells)
    else:
        selected_coords = set(cols_by_coord.keys())

    # Flatten to the concrete column names for all selected coords
    series_cols: List[str] = []
    for coord in selected_coords:
        series_cols.extend(cols_by_coord.get(coord, []))
    # Build list of (name, values)
    series: List[Tuple[str, List[float]]] = []
    for c in series_cols:
        vals = [float(r[col_idx[c]]) if r[col_idx[c]] else 0.0 for r in rows]
        if max(vals) >= float(min_peak):
            series.append((c, vals))

    # Limit number of series for readability
    series = series[:max_series]
    if not series:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        for name, vals in series:
            ax.plot(ticks, vals, linewidth=1.6, label=name)
        ax.set_xlabel("tick")
        ax.set_ylabel("proportion of agents (prevalence)")
        ax.set_title("Cell-variant S-curves")
        ax.grid(True, alpha=0.3)
        if len(series) <= 30:
            ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
    finally:
        plt.close(fig)


def draw_network(
    population,
    metric_map: Dict[int, float],
    title: str,
    out_path: Path,
    cmap_name: str,
    vmin: float,
    vmax: float,
    tick: int,
) -> None:
    G = population.graph
    nodes = sorted(G.nodes())
    values = [metric_map.get(n, 0.0) for n in nodes]
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = mpl.cm.get_cmap(cmap_name)
    colors = [cmap(norm(v)) for v in values]

    comp_ids = [G.nodes[n].get("component_id", -1) for n in nodes]
    unique_cids = sorted(set(comp_ids))
    comp_cmap = mpl.cm.get_cmap("tab20", max(1, len(unique_cids)))
    cid_to_color = {cid: comp_cmap(i) for i, cid in enumerate(unique_cids)}
    edge_colors = [cid_to_color[cid] for cid in comp_ids]

    pos = nx.spring_layout(G, seed=42)
    fig, ax = plt.subplots(figsize=(6, 6))
    try:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=nodes,
            node_color=colors,
            node_size=300,
            edgecolors=edge_colors,
            linewidths=2.0,
            ax=ax,
        )
        nx.draw_networkx_edges(G, pos, alpha=0.4, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)

        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.7)
        cbar.set_label(title)

        handles = []
        for cid in unique_cids:
            handles.append(
                mlines.Line2D(
                    [],
                    [],
                    linestyle="",
                    marker="o",
                    markersize=8,
                    markerfacecolor="white",
                    markeredgecolor=cid_to_color[cid],
                    markeredgewidth=2.0,
                    label=f"component {cid}",
                )
            )
        if len(handles) <= 12:
            ax.legend(
                handles=handles,
                title="Components",
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                frameon=False,
            )

        ax.set_title(title)
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
    finally:
        plt.close(fig)
