"""
Generate a diagram of the simulation time-step loop.

Shows the four phases executed each tick:
    1. Apply Events  →  2. Communicate  →  3. Adopt  →  4. Compress

Usage:
    python figures/simulation_timestep_diagram.py          # saves PDF + PNG
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── style (matches agent_adoption_diagram.py) ────────────────────────────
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
C_BG = "#FFFFFF"
C_ARROW = "#555555"
C_AGENT = "#4878A8"
C_FOCAL = "#2B5B8A"
C_RED = "#C0392B"

C_EV_FC, C_EV_EC, C_EV_TX = "#FFF3E0", "#E65100", "#BF360C"
C_CM_FC, C_CM_EC, C_CM_TX = "#E3F2FD", "#1565C0", "#0D47A1"
C_AD_FC, C_AD_EC, C_AD_TX = "#EDE7F6", "#9575CD", "#4A148C"
C_CP_FC, C_CP_EC, C_CP_TX = "#FFF9C4", "#F9A825", "#F57F17"

# ── figure ───────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=300)
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)
ax.set_xlim(-0.3, 10.7)
ax.set_ylim(-0.15, 4.75)
ax.set_aspect("equal")
ax.axis("off")


# ── helpers ──────────────────────────────────────────────────────────────
def agent_circle(x, y, r=0.22, label="", color=C_AGENT,
                 fontsize=7, bold=False, zorder=5):
    c = plt.Circle((x, y), r, fc=color, ec="white", lw=1.2, zorder=zorder)
    ax.add_patch(c)
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
            color="white", fontweight="bold" if bold else "normal",
            zorder=zorder + 1)


def tiny_node(x, y, r=0.09, color=C_AGENT, zorder=6):
    c = plt.Circle((x, y), r, fc=color, ec="white", lw=0.6, zorder=zorder)
    ax.add_patch(c)


def tiny_edge(xy0, xy1, color="#94B8D4", lw=0.7, zorder=5):
    ax.plot([xy0[0], xy1[0]], [xy0[1], xy1[1]], color=color, lw=lw,
            zorder=zorder, solid_capstyle="round")


def fancy_arrow(xy0, xy1, color=C_ARROW, lw=1.0, rad=0.0,
                shrinkA=12, shrinkB=12, zorder=3, style="-|>"):
    a = FancyArrowPatch(
        xy0, xy1, arrowstyle=style,
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw,
        shrinkA=shrinkA, shrinkB=shrinkB,
        mutation_scale=9, zorder=zorder,
    )
    ax.add_patch(a)


def rbox(x, y, w, h, fc="#EEE", ec="#999", lw=0.8, zorder=2):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10",
                       fc=fc, ec=ec, lw=lw, zorder=zorder)
    ax.add_patch(b)


def sig_row(x, y, letters, cw=0.30, ch=0.16, zorder=6):
    """Draw a row of coloured cells representing a paradigm signature."""
    cmap = {"A": "#BBDEFB", "B": "#C8E6C9", "C": "#FFE0B2", "D": "#F8BBD0"}
    for j, p in enumerate(letters):
        rx = x + j * cw
        rect = plt.Rectangle((rx, y), cw, ch, fc=cmap.get(p, "#EEE"),
                              ec="#AAAAAA", lw=0.3, zorder=zorder)
        ax.add_patch(rect)
        ax.text(rx + cw / 2, y + ch / 2, p, ha="center", va="center",
                fontsize=5, color="#444444", zorder=zorder + 1)


# ── layout parameters ────────────────────────────────────────────────────
box_w = 2.20
box_h = 3.50
box_y = 0.20
gap = 0.45
box_cy = box_y + box_h / 2          # 1.95

xs = [0.10 + i * (box_w + gap) for i in range(4)]

phases = [
    ("1. Apply Events", C_EV_FC, C_EV_EC),
    ("2. Communicate",  C_CM_FC, C_CM_EC),
    ("3. Adopt",        C_AD_FC, C_AD_EC),
    ("4. Compress",     C_CP_FC, C_CP_EC),
]

# ── draw phase boxes and titles (no inter-box arrows) ────────────────────
for i, (label, fc, ec) in enumerate(phases):
    rbox(xs[i], box_y, box_w, box_h, fc=fc, ec=ec)
    ax.text(xs[i] + box_w / 2, box_y + box_h + 0.28, label,
            ha="center", va="bottom", fontsize=9, fontweight="bold",
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F2F2F2",
                      ec="#CCCCCC", lw=0.5))


# ═════════════════════════════════════════════════════════════════════════
#  1 — APPLY EVENTS  (centred: 4 items spanning ±1.05 around box_cy)
# ═════════════════════════════════════════════════════════════════════════
ecx = xs[0] + box_w / 2
nr = 0.09
nc = C_AGENT
ec_line = "#94B8D4"
lbl_x = xs[0] + 0.25
ev_ys = [box_cy + 1.05, box_cy + 0.35, box_cy - 0.35, box_cy - 1.05]

# ── split ──
ax.text(lbl_x, ev_ys[0], "split", ha="left", va="center",
        fontsize=7.5, color=C_EV_TX, fontweight="bold")
sx = ecx + 0.30
sy = ev_ys[0]
pts = [(sx - 0.22, sy + 0.14), (sx + 0.22, sy + 0.14),
       (sx - 0.22, sy - 0.14), (sx + 0.22, sy - 0.14)]
for p in pts:
    tiny_node(*p, r=nr, color=nc)
for i in range(4):
    for j in range(i + 1, 4):
        tiny_edge(pts[i], pts[j], color=ec_line, lw=0.5)
ax.plot([sx, sx], [sy - 0.24, sy + 0.24], color=C_RED, lw=0.8,
        ls=(0, (2, 2)), zorder=8)

# ── merge ──
ax.text(lbl_x, ev_ys[1], "merge", ha="left", va="center",
        fontsize=7.5, color=C_EV_TX, fontweight="bold")
mx = ecx + 0.30
my = ev_ys[1]
lp = [(mx - 0.30, my + 0.10), (mx - 0.30, my - 0.10)]
rp = [(mx + 0.30, my + 0.10), (mx + 0.30, my - 0.10)]
for p in lp + rp:
    tiny_node(*p, r=nr, color=nc)
tiny_edge(lp[0], lp[1], color=ec_line, lw=0.5)
tiny_edge(rp[0], rp[1], color=ec_line, lw=0.5)
fancy_arrow((mx - 0.15, my), (mx + 0.00, my), color="#66BB6A",
            lw=0.7, shrinkA=0, shrinkB=0, style="-|>", zorder=8)
fancy_arrow((mx + 0.15, my), (mx + 0.00, my), color="#66BB6A",
            lw=0.7, shrinkA=0, shrinkB=0, style="-|>", zorder=8)

# ── cascade ──
ax.text(lbl_x, ev_ys[2], "cascade", ha="left", va="center",
        fontsize=7.5, color=C_EV_TX, fontweight="bold")
gx = ecx + 0.30
gy = ev_ys[2]
casc_nodes = [(gx - 0.20, gy + 0.15), (gx + 0.20, gy + 0.15),
              (gx - 0.20, gy - 0.15), (gx + 0.20, gy - 0.15)]
affected = {0, 2}
for k, p in enumerate(casc_nodes):
    col = "#E65100" if k in affected else nc
    tiny_node(*p, r=nr, color=col)
for i, j in [(0, 1), (0, 2), (1, 3), (2, 3)]:
    tiny_edge(casc_nodes[i], casc_nodes[j], color=ec_line, lw=0.5)
for k in affected:
    ax.text(casc_nodes[k][0] + 0.12, casc_nodes[k][1] + 0.03, "*",
            ha="center", va="center", fontsize=7, color="#E65100",
            fontweight="bold", zorder=8)

# ── policy change ──
ax.text(lbl_x, ev_ys[3], "policy\nchange", ha="left", va="center",
        fontsize=7.5, color=C_EV_TX, fontweight="bold", linespacing=1.2)
px0 = ecx + 0.18
py = ev_ys[3]
ax.text(px0, py, "$\\pi$", ha="center", va="center",
        fontsize=8, color="#999999", zorder=7)
fancy_arrow((px0 + 0.12, py), (px0 + 0.38, py),
            color=C_EV_EC, lw=0.8, shrinkA=0, shrinkB=0,
            style="-|>", zorder=8)
ax.text(px0 + 0.50, py, "$\\pi'$", ha="center", va="center",
        fontsize=8, color=C_EV_TX, fontweight="bold", zorder=7)


# ═════════════════════════════════════════════════════════════════════════
#  2 — COMMUNICATE  (centred on box_cy)
# ═════════════════════════════════════════════════════════════════════════
ccx = xs[1] + box_w / 2
focal_y = box_cy

agent_circle(ccx, focal_y, r=0.26, label="$a_i$", color=C_FOCAL,
             fontsize=8, bold=True)

nbr_dy = 0.80
nbrs = [
    (ccx - 0.65, focal_y + nbr_dy, "$a_1$"),
    (ccx + 0.65, focal_y + nbr_dy, "$a_2$"),
    (ccx - 0.65, focal_y - nbr_dy, "$a_3$"),
    (ccx + 0.65, focal_y - nbr_dy, "$a_4$"),
]
for nx, ny, lab in nbrs:
    agent_circle(nx, ny, r=0.20, label=lab, fontsize=6.5)
    fancy_arrow((ccx, focal_y),
                (nx, ny), color=C_CM_EC, lw=0.8,
                shrinkA=11, shrinkB=9, style="-|>")


# ═════════════════════════════════════════════════════════════════════════
#  3 — ADOPT  (inbox + lexicon same size, vertically centred, connected)
# ═════════════════════════════════════════════════════════════════════════
acx = xs[2] + box_w / 2
adx = xs[2]

# sub-box dimensions (identical for inbox and lexicon)
sub_w = 1.85
sub_h = 1.10
arrow_gap = 0.50                            # ~1 cm gap for a visible arrow
total_h = 2 * sub_h + arrow_gap
margin = (box_h - total_h) / 2

inbox_y = box_y + margin + sub_h + arrow_gap   # bottom of inbox sub-box
lexicon_y = box_y + margin                      # bottom of lexicon sub-box
sub_x = adx + (box_w - sub_w) / 2              # centred horizontally

# ── inbox ──
rbox(sub_x, inbox_y, sub_w, sub_h, fc="#FDF5E6", ec="#D4B87A", lw=0.6)
ax.text(sub_x + sub_w / 2, inbox_y + sub_h - 0.14, "inbox",
        ha="center", va="center", fontsize=7, fontweight="bold",
        color="#8B6914")

# message rows: agent label, stem/slot text, then a single form cell
form_cw, form_ch = 0.24, 0.18
messages = [
    ("$a_1$", "stem$_2$, slot$_0$", False),
    ("$a_2$", "stem$_1$, slot$_2$", True),     # adopted
    ("$a_3$", "stem$_3$, slot$_1$", False),
]
msg_spacing = 0.26
for ri, (src, meta, adopted) in enumerate(messages):
    ry = inbox_y + sub_h - 0.42 - ri * msg_spacing
    ax.text(sub_x + 0.16, ry, src, ha="left", va="center",
            fontsize=5.5, color="#555555", zorder=7)
    ax.text(sub_x + 0.50, ry, meta, ha="left", va="center",
            fontsize=5, color="#999999", zorder=7)
    fcx = sub_x + sub_w - 0.38
    if adopted:
        fc_, ec_, lw_ = "#FADBD8", C_RED, 0.7
    else:
        fc_, ec_, lw_ = "#E8E8E8", "#BBBBBB", 0.3
    rect = plt.Rectangle((fcx, ry - form_ch / 2), form_cw, form_ch,
                          fc=fc_, ec=ec_, lw=lw_, zorder=6)
    ax.add_patch(rect)

# ── arrow connecting inbox bottom to lexicon top ──
fancy_arrow((acx, inbox_y), (acx, lexicon_y + sub_h),
            color=C_AD_EC, lw=1.2, shrinkA=4, shrinkB=4, style="-|>")

# ── lexicon ──
rbox(sub_x, lexicon_y, sub_w, sub_h, fc="#E8F5E9", ec="#66BB6A", lw=0.6)
ax.text(sub_x + sub_w / 2, lexicon_y + sub_h - 0.14, "lexicon",
        ha="center", va="center", fontsize=7, fontweight="bold",
        color="#2E7D32")

# lexicon grid: 4 rows × 4 cols
lex_rows, lex_cols = 4, 4
gcw, gch = 0.28, 0.16
grid_w = lex_cols * gcw
grid_h = lex_rows * gch
# shift grid right to make room for a_i label inside the sub-box
lgx0 = sub_x + (sub_w - grid_w) / 2 + 0.12
lgy0 = lexicon_y + 0.08

# a_i label inside the lexicon sub-box, to the left of the grid
ax.text(lgx0 - 0.10, lgy0 + grid_h / 2, "$a_i$",
        ha="right", va="center", fontsize=7, color=C_FOCAL,
        fontweight="bold", zorder=7)
target_cell = (0, 2)
for r in range(lex_rows):
    for c in range(lex_cols):
        rx = lgx0 + c * gcw
        ry = lgy0 + (lex_rows - 1 - r) * gch
        if (r, c) == target_cell:
            fc_, ec_, lw_ = "#FADBD8", C_RED, 0.7
        else:
            fc_, ec_, lw_ = "white", "#CCCCCC", 0.3
        rect = plt.Rectangle((rx, ry), gcw, gch, fc=fc_, ec=ec_,
                              lw=lw_, zorder=6)
        ax.add_patch(rect)


# ═════════════════════════════════════════════════════════════════════════
#  4 — COMPRESS  (4-col signatures; arrow connects grids; Π italic & raised)
# ═════════════════════════════════════════════════════════════════════════
cpcx = xs[3] + box_w / 2
sig_cols = 4
sig_cw = 0.28
sig_ch = 0.16
sig_row_h = 0.22          # vertical pitch between rows
n_sig_rows = 4
sig_x0 = cpcx - (sig_cols * sig_cw) / 2

# vertically centre: before_title + grid + arrow + grid + after_title
grid_block = n_sig_rows * sig_row_h       # 0.88
title_h = 0.20
comp_arrow_gap = 0.55
total_comp = title_h + grid_block + comp_arrow_gap + grid_block + title_h  # 2.36
comp_margin = (box_h - total_comp) / 2

# before
before_title_y = box_y + box_h - comp_margin
ax.text(cpcx, before_title_y - 0.10, "before", ha="center", va="center",
        fontsize=6, fontweight="bold", color=C_CP_TX)

before_grid_top = before_title_y - title_h
before = [list("ABCD"), list("ABDA"), list("ACCD"), list("BBCD")]
for i, row in enumerate(before):
    sig_row(sig_x0, before_grid_top - (i + 1) * sig_row_h + (sig_row_h - sig_ch),
            row, cw=sig_cw, ch=sig_ch)

before_grid_bot = before_grid_top - n_sig_rows * sig_row_h

# arrow connecting bottom of before grid to top of after grid
after_grid_top = before_grid_bot - comp_arrow_gap
fancy_arrow((cpcx, before_grid_bot), (cpcx, after_grid_top),
            color=C_CP_EC, lw=1.2, shrinkA=4, shrinkB=4, style="-|>")

# Π label — italic, placed beside the arrow slightly above midpoint
pi_y = (before_grid_bot + after_grid_top) / 2 + 0.05
ax.text(cpcx + 0.22, pi_y, "$\\mathit{\\Pi}$",
        ha="left", va="center", fontsize=8, color=C_CP_TX, zorder=7)

# after grid
after = [list("ABCD"), list("ABCD"), list("ACCD"), list("ABCD")]
for i, row in enumerate(after):
    sig_row(sig_x0, after_grid_top - (i + 1) * sig_row_h + (sig_row_h - sig_ch),
            row, cw=sig_cw, ch=sig_ch)

after_grid_bot = after_grid_top - n_sig_rows * sig_row_h

# "after" label below the bottom grid
ax.text(cpcx, after_grid_bot - 0.10, "after", ha="center", va="center",
        fontsize=6, fontweight="bold", color=C_CP_TX)


# ── save ─────────────────────────────────────────────────────────────────
fig.tight_layout(pad=0.3)
for fmt in ("pdf", "png"):
    fig.savefig(f"figures/simulation_timestep_diagram.{fmt}",
                bbox_inches="tight", facecolor=C_BG, dpi=300)
    print(f"Saved \u2192 figures/simulation_timestep_diagram.{fmt}")
plt.close(fig)
