"""
Generate a publication-quality panel of the four graph topologies used in the
topology experiment family (paper_experiment_matrix.md, family: topology).

Topology conditions  –  N = 20 agents each:
  (a) Complete
  (b) Erdős–Rényi   p = 4 / (N-1) ≈ 0.21
  (c) Scale-free    m = 2
  (d) Log-normal    μ = 1.2, σ = 0.35

Graph-generation logic mirrors core/network.py exactly.

Usage:
    python figures/graph_topology_diagram.py        # saves PDF + PNG
"""

import math
import random

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import networkx as nx

# ── style (matches existing figure scripts) ──────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── colours ───────────────────────────────────────────────────────────────────
C_BG    = "#FFFFFF"
C_AGENT = "#4878A8"
C_HUB   = "#2B5B8A"
C_EDGE  = "#94B8D4"
C_LABEL = "#333333"
C_PARAM = "#555555"

# ── parameters ────────────────────────────────────────────────────────────────
N    = 20
SEED = 42

# Per-graph seeds (graph structure + layout).  Chosen so no nodes crowd the
# panel labels.
SEED_ER_GRAPH  = SEED;  SEED_ER_LAYOUT  = SEED + 1
SEED_SF_GRAPH  = SEED;  SEED_SF_LAYOUT  = SEED
SEED_LN_GRAPH  = 7;     SEED_LN_LAYOUT  = 65


# ── graph generators (mirror core/network.py) ────────────────────────────────

def build_complete(n: int) -> nx.Graph:
    return nx.complete_graph(n)


def build_erdos_renyi(n: int, p: float, seed: int) -> nx.Graph:
    rng = random.Random(seed)
    G = nx.fast_gnp_random_graph(n, p, seed=seed)
    if not nx.is_connected(G):
        comps = [list(c) for c in nx.connected_components(G)]
        for a, b in zip(comps, comps[1:]):
            G.add_edge(rng.choice(a), rng.choice(b))
    return G


def build_scale_free(n: int, m: int, seed: int) -> nx.Graph:
    return nx.barabasi_albert_graph(n, m, seed=seed)


def build_log_normal(n: int, mu: float, sigma: float, seed: int) -> nx.Graph:
    rng = random.Random(seed)
    deg_seq = [max(1, round(rng.lognormvariate(mu, sigma))) for _ in range(n)]
    if sum(deg_seq) % 2 == 1:
        deg_seq[rng.randrange(n)] += 1
    H = nx.configuration_model(deg_seq, seed=seed)
    H = nx.Graph(H)
    H.remove_edges_from(nx.selfloop_edges(H))
    if not nx.is_connected(H):
        comps = [list(c) for c in nx.connected_components(H)]
        for a, b in zip(comps, comps[1:]):
            H.add_edge(rng.choice(a), rng.choice(b))
    return H


# ── normalise positions into a fixed window so all axes are identical ─────────
def normalise_pos(pos: dict, margin: float = 0.88) -> dict:
    """Centre and scale positions to fit within [-margin, margin]² ."""
    xs = [x for x, y in pos.values()]
    ys = [y for x, y in pos.values()]
    xc = (min(xs) + max(xs)) / 2
    yc = (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    scale = 2 * margin / span
    return {n: ((x - xc) * scale, (y - yc) * scale) for n, (x, y) in pos.items()}


# ── build graphs ──────────────────────────────────────────────────────────────
p_er = 4.0 / (N - 1)          # ≈ 0.2105…  (mean degree ≈ 4)

G_complete = build_complete(N)
G_er       = build_erdos_renyi(N, p=p_er,      seed=SEED_ER_GRAPH)
G_sf       = build_scale_free(N, m=2,           seed=SEED_SF_GRAPH)
G_ln       = build_log_normal(N, mu=1.2, sigma=0.35, seed=SEED_LN_GRAPH)


# ── compute and normalise layouts ─────────────────────────────────────────────
pos_complete = normalise_pos(nx.circular_layout(G_complete))
pos_er       = normalise_pos(nx.spring_layout(G_er, seed=SEED_ER_LAYOUT,
                                               k=1.5/math.sqrt(N), iterations=300))
pos_sf       = normalise_pos(nx.spring_layout(G_sf, seed=SEED_SF_LAYOUT,
                                               k=1.4/math.sqrt(N), iterations=300))
pos_ln       = normalise_pos(nx.spring_layout(G_ln, seed=SEED_LN_LAYOUT,
                                               k=1.5/math.sqrt(N), iterations=300))


# ── helper: degree-based node styling ─────────────────────────────────────────
def degree_styling(G: nx.Graph, base_sz: float = 70.0, scale: float = 10.0,
                   hub_thresh_mult: float = 1.6):
    degs   = dict(G.degree())
    mean_d = sum(degs.values()) / len(degs)
    sizes  = [max(25.0, base_sz + (degs[n] - mean_d) * scale) for n in G.nodes()]
    colors = [C_HUB if degs[n] >= hub_thresh_mult * mean_d else C_AGENT
              for n in G.nodes()]
    return sizes, colors


# ── panel specifications ──────────────────────────────────────────────────────
panels = [
    {
        "G":          G_complete,
        "pos":        pos_complete,
        "sublabel":   "(a)",
        "title":      "Complete",
        "params":     f"$N = {N}$",
        "edge_alpha": 0.10,
        "base_sz":    55.0,
        "scale":      0.0,
    },
    {
        "G":          G_er,
        "pos":        pos_er,
        "sublabel":   "(b)",
        "title":      "Erdős–Rényi",
        "params":     r"$p = 4/(N{-}1) \approx 0.21$",
        "edge_alpha": 0.65,
        "base_sz":    70.0,
        "scale":      6.0,
    },
    {
        "G":          G_sf,
        "pos":        pos_sf,
        "sublabel":   "(c)",
        "title":      "Scale-Free",
        "params":     "$m = 2$",
        "edge_alpha": 0.65,
        "base_sz":    45.0,
        "scale":      14.0,
    },
    {
        "G":          G_ln,
        "pos":        pos_ln,
        "sublabel":   "(d)",
        "title":      "Log-Normal",
        "params":     r"$\mu{=}1.2,\;\sigma{=}0.35$",
        "edge_alpha": 0.65,
        "base_sz":    70.0,
        "scale":      8.0,
    },
]

# ── fixed axes window (same for every panel → consistent title/subtitle y) ────
AX_LIM = 1.05          # all panels share xlim/ylim = [-AX_LIM, AX_LIM]
TITLE_PAD  = 5         # points above the axes frame
SUBTITLE_Y = -0.10     # transAxes y for parameter string


# ── figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(7.2, 2.40), facecolor=C_BG)
gs  = gridspec.GridSpec(
    1, 4, figure=fig,
    wspace=0.06, hspace=0.0,
    left=0.01, right=0.99,
    bottom=0.22, top=0.82,
)

for col, spec in enumerate(panels):
    G   = spec["G"]
    pos = spec["pos"]
    ax  = fig.add_subplot(gs[0, col])
    ax.set_facecolor(C_BG)
    ax.set_aspect("equal")
    ax.axis("off")

    # Fix every panel to the same coordinate window so titles/subtitles align.
    ax.set_xlim(-AX_LIM, AX_LIM)
    ax.set_ylim(-AX_LIM, AX_LIM)

    sizes, colors = degree_styling(G, base_sz=spec["base_sz"], scale=spec["scale"])

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color=C_EDGE, width=0.6, alpha=spec["edge_alpha"],
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=sizes, node_color=colors,
        linewidths=0.5, edgecolors="white",
    )

    # Title: "(a) Complete" — placed below the graph
    ax.text(0.50, -0.06, f"{spec['sublabel']} {spec['title']}",
            transform=ax.transAxes,
            ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_LABEL)



# ── save ──────────────────────────────────────────────────────────────────────
for fmt in ("pdf", "png"):
    out = f"figures/graph_topology_diagram.{fmt}"
    fig.savefig(out, bbox_inches="tight", facecolor=C_BG, dpi=300)
    print(f"Saved \u2192 {out}")

plt.close(fig)
