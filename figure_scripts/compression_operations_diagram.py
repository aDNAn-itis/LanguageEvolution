"""
Generate a diagram of the three compression policies supported by the model:

    (a) No compression
    (b) Class consensus   — within each alternant-set class, snap minority
                            signatures to the modal pattern (preserves the
                            alternant count k).
    (c) Global drift      — compare each signature against the whole
                            inventory and snap to the dominant nearby one
                            (Hamming radius r); can drop alternants,
                            drifting toward simpler patterns.

All three panels operate on the same 7-stem population so the contrast
between policies is direct.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── style ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── colours ──────────────────────────────────────────────────────────────
C_BG       = "#FFFFFF"
C_ARROW    = "#555555"
C_RED      = "#C0392B"

ALT_COLORS = [
    "#BFD7EE",   # 0 — light blue
    "#F8B4A4",   # 1 — salmon
    "#B2DF8A",   # 2 — green
]

C_PANEL_A = "#F5F5F5"
C_PANEL_B = "#EDE7F6"
C_PANEL_C = "#E8F5E9"
C_PANEL_E = "#CCCCCC"

# ── shared population ────────────────────────────────────────────────────
#
# 3 uniform stems   (0,0,0,0,0,0)         — pattern A
# 3 B-pattern stems (0,0,1,0,0,0)         — pattern B
# 1 B' stem         (1,0,0,0,0,0)         — same alt-set {0,1} as B, but
#                                           the alternant is at a different
#                                           slot.
#
# (b) Class consensus (τ = 0.6):
#   {0}    s_1..s_3      modal uniform                          no change
#   {0,1}  s_4..s_6 (B), s_7 (B')   modal (0,0,1,0,0,0)  3/4=0.75 ≥ τ
#                                   → s_7 rewritten to (0,0,1,0,0,0)
#
# (c) Hamming drift (r = 1/6, τ = 0.6, score = count / √k):
#   s_4..s_6 (B): neighbours self [score 3/√2 ≈ 2.12] and uniform [3.00].
#                  dominance 3.00/5.12 ≈ 0.59 < τ → no change.
#   s_7 (B'):     neighbours self [0.71] and uniform [3.00].
#                  dominance 3.00/3.71 ≈ 0.81 ≥ τ → s_7 → (0,0,0,0,0,0).
#
# Same source row (s_7) lands at different targets under (b) and (c):
# (b) keeps the {0,1} alternant set; (c) collapses it.

POP_BEFORE = [
    ("$s_1$", (0, 0, 0, 0, 0, 0)),
    ("$s_2$", (0, 0, 0, 0, 0, 0)),
    ("$s_3$", (0, 0, 0, 0, 0, 0)),
    ("$s_4$", (0, 0, 1, 0, 0, 0)),
    ("$s_5$", (0, 0, 1, 0, 0, 0)),
    ("$s_6$", (0, 0, 1, 0, 0, 0)),
    ("$s_7$", (1, 0, 0, 0, 0, 0)),
]

POP_AFTER_CLASS = [
    ("$s_1$", (0, 0, 0, 0, 0, 0)),
    ("$s_2$", (0, 0, 0, 0, 0, 0)),
    ("$s_3$", (0, 0, 0, 0, 0, 0)),
    ("$s_4$", (0, 0, 1, 0, 0, 0)),
    ("$s_5$", (0, 0, 1, 0, 0, 0)),
    ("$s_6$", (0, 0, 1, 0, 0, 0)),
    ("$s_7$", (0, 0, 1, 0, 0, 0)),
]
CHANGES_CLASS = {6}

POP_AFTER_DRIFT = [
    ("$s_1$", (0, 0, 0, 0, 0, 0)),
    ("$s_2$", (0, 0, 0, 0, 0, 0)),
    ("$s_3$", (0, 0, 0, 0, 0, 0)),
    ("$s_4$", (0, 0, 1, 0, 0, 0)),
    ("$s_5$", (0, 0, 1, 0, 0, 0)),
    ("$s_6$", (0, 0, 1, 0, 0, 0)),
    ("$s_7$", (0, 0, 0, 0, 0, 0)),
]
CHANGES_DRIFT = {6}


# ── geometry ─────────────────────────────────────────────────────────────
CELL_W  = 0.32
CELL_H  = 0.32
LABEL_W = 0.42
GRID_W  = LABEL_W + 6 * CELL_W          # 2.34
GRID_H  = 7 * CELL_H                     # 2.24

ROW_H   = 3.05
ROW_GAP = 0.45

DESC_X      = 0.30
TITLE_RIGHT = 2.50      # right edge of the slim title/description column
BEFORE_X    = TITLE_RIGHT + 0.40
ARROW_GAP   = 1.40
AFTER_X     = BEFORE_X + GRID_W + ARROW_GAP
PANEL_W     = AFTER_X + GRID_W + 0.30

# panel y positions (bottom of panel box)
y_C = 0.0
y_B = y_C + ROW_H + ROW_GAP
y_A = y_B + ROW_H + ROW_GAP

X_MIN = -0.20
X_MAX = PANEL_W + 0.20
Y_MIN = -0.40
Y_MAX = y_A + ROW_H + 0.30

fig_w = 9.0
fig_h = fig_w * (Y_MAX - Y_MIN) / (X_MAX - X_MIN)

fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)
ax.set_xlim(X_MIN, X_MAX)
ax.set_ylim(Y_MIN, Y_MAX)
ax.set_aspect("equal")
ax.axis("off")


# ── helpers ──────────────────────────────────────────────────────────────
def panel_box(x, y, w, h, fc, ec=C_PANEL_E, lw=0.8):
    b = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.10",
        fc=fc, ec=ec, lw=lw, zorder=1,
    )
    ax.add_patch(b)


def fancy_arrow(xy0, xy1, color=C_ARROW, lw=1.4,
                mutation_scale=12, shrinkA=2, shrinkB=2, zorder=3):
    a = FancyArrowPatch(
        xy0, xy1, arrowstyle="-|>",
        color=color, lw=lw,
        shrinkA=shrinkA, shrinkB=shrinkB,
        mutation_scale=mutation_scale, zorder=zorder,
    )
    ax.add_patch(a)


def draw_signature_grid(x0, y0, population, change_rows=None):
    change_rows = change_rows or set()

    # slot index header (no "slot" caption above it)
    for j in range(6):
        cx = x0 + LABEL_W + j * CELL_W + CELL_W / 2
        ax.text(cx, y0 + GRID_H + 0.13, str(j),
                ha="center", va="center", fontsize=6.5,
                color="#555555", fontweight="bold")

    for i, (label, sig) in enumerate(population):
        yy = y0 + GRID_H - (i + 1) * CELL_H
        ax.text(x0 + LABEL_W - 0.05, yy + CELL_H / 2, label,
                ha="right", va="center", fontsize=7.5, color="#222222")
        for j, alt in enumerate(sig):
            xx = x0 + LABEL_W + j * CELL_W
            r = plt.Rectangle((xx, yy), CELL_W, CELL_H,
                              fc=ALT_COLORS[alt], ec="#888888",
                              lw=0.4, zorder=2)
            ax.add_patch(r)
            ax.text(xx + CELL_W / 2, yy + CELL_H / 2, str(alt),
                    ha="center", va="center", fontsize=6.5,
                    color="#222222", zorder=3)
        if i in change_rows:
            outline = plt.Rectangle(
                (x0 + LABEL_W, yy), 6 * CELL_W, CELL_H,
                fc="none", ec=C_RED, lw=1.6, zorder=4,
            )
            ax.add_patch(outline)


def cells_center_x(grid_x_left):
    """X coordinate of the centre of the coloured-cell region of a grid."""
    return grid_x_left + LABEL_W + 3 * CELL_W


def draw_panel(y_base, *, label, title, subtitle,
               after_pop, change_rows, arrow_label):
    # title — bold, top-left
    title_y = y_base + ROW_H - 0.36
    ax.text(DESC_X, title_y, f"({label}) {title}",
            ha="left", va="center", fontsize=11, fontweight="bold",
            color="#333333")
    # short 1–2 line description below
    desc_y = title_y - 0.50
    for line in subtitle:
        ax.text(DESC_X, desc_y, line, ha="left", va="center",
                fontsize=7.5, color="#444444")
        desc_y -= 0.30

    grid_y = y_base + 0.20

    # Before / After labels — centred on the *cells*, not the full grid
    label_y = grid_y + GRID_H + 0.32
    ax.text(cells_center_x(BEFORE_X), label_y, "Before",
            ha="center", va="bottom", fontsize=8.5,
            fontweight="bold", color="#333333")
    ax.text(cells_center_x(AFTER_X), label_y, "After",
            ha="center", va="bottom", fontsize=8.5,
            fontweight="bold", color="#333333")

    # Grids
    draw_signature_grid(BEFORE_X, grid_y, POP_BEFORE)
    draw_signature_grid(AFTER_X, grid_y, after_pop, change_rows=change_rows)

    # arrow — placed slightly below cell-row vertical centre so the label
    # has space above it
    ay = grid_y + GRID_H / 2 - 0.25
    fancy_arrow((BEFORE_X + GRID_W + 0.10, ay),
                (AFTER_X - 0.10, ay))
    if arrow_label:
        mx = (BEFORE_X + GRID_W + AFTER_X) / 2
        ax.text(mx, ay + 0.45, arrow_label,
                ha="center", va="center", fontsize=7,
                color="#555555", fontstyle="italic")


# ── panels ───────────────────────────────────────────────────────────────
draw_panel(
    y_A,
    label="a", title="No compression",
    subtitle=[
        "No-op. Signatures left untouched.",
    ],
    after_pop=POP_BEFORE,
    change_rows=set(),
    arrow_label="identity",
)

draw_panel(
    y_B,
    label="b", title="Class consensus",
    subtitle=[
        "Group by alternant set;",
        "snap minority to the modal.",
        "Alternant count preserved.",
    ],
    after_pop=POP_AFTER_CLASS,
    change_rows=CHANGES_CLASS,
    arrow_label=r"align $s_7 \to s_{4-6}$",
)

draw_panel(
    y_C,
    label="c", title="Global drift",
    subtitle=[
        "Compare against all signatures;",
        "snap to the dominant nearby one.",
        "Can drop alternants.",
    ],
    after_pop=POP_AFTER_DRIFT,
    change_rows=CHANGES_DRIFT,
    arrow_label=r"align $s_7 \to s_{1-3}$",
)


# ── save ─────────────────────────────────────────────────────────────────
fig.tight_layout(pad=0.3)
out_dir = Path(__file__).resolve().parent
for fmt in ("pdf", "png"):
    out_path = out_dir / f"compression_operations_diagram.{fmt}"
    fig.savefig(out_path, bbox_inches="tight", facecolor=C_BG, dpi=300)
    print(f"Saved → {out_path}")
plt.close(fig)
