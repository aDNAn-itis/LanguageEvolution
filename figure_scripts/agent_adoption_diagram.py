"""
Generate a diagram of the agent interaction / adoption cycle.

Usage:
    python figures/agent_adoption_diagram.py          # saves PDF + PNG
"""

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

# IPA-safe font for table cells
IPA_FONT = {"family": "DejaVu Serif"}

# colours
C_AGENT   = "#4878A8"
C_FOCAL   = "#2B5B8A"
C_INBOX   = "#FDF5E6"
C_ADOPT   = "#EDE7F6"
C_LEXICON = "#E8F5E9"
C_ARROW   = "#555555"
C_RED     = "#C0392B"
C_BG      = "#FFFFFF"
C_EDGE    = "#94B8D4"

fig, ax = plt.subplots(figsize=(9.0, 3.6), dpi=300)
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)
ax.set_xlim(-0.8, 14.0)
ax.set_ylim(-0.8, 5.6)
ax.set_aspect("equal")
ax.axis("off")


# ── helpers ──────────────────────────────────────────────────────────────
def agent_circle(x, y, r=0.30, label="", color=C_AGENT, fontsize=8.5,
                 bold=False, zorder=5):
    c = plt.Circle((x, y), r, fc=color, ec="white", lw=1.6, zorder=zorder)
    ax.add_patch(c)
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
            color="white", fontweight="bold" if bold else "normal",
            zorder=zorder + 1)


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


def table(x, y, rows, cw, rh=0.28, highlight=None, zorder=6, fs=6.0):
    """rows = list[list[str]], cw = list of col widths."""
    hl = highlight or {}
    for i, row in enumerate(rows):
        yy = y + (len(rows) - 1 - i) * rh
        for j, cell in enumerate(row):
            xx = x + sum(cw[:j])
            is_hdr = (i == 0)
            fc_ = "#D5D5D5" if is_hdr else "white"
            tc = "#222222"
            tw = "bold" if is_hdr else "normal"
            if (i, j) in hl:
                fc_ = "#FADBD8"
                tc = C_RED
                tw = "bold"
            r = plt.Rectangle((xx, yy), cw[j], rh, fc=fc_, ec="#BBBBBB",
                               lw=0.4, zorder=zorder)
            ax.add_patch(r)
            ax.text(xx + cw[j] / 2, yy + rh / 2, cell,
                    ha="center", va="center", fontsize=fs, color=tc,
                    fontweight=tw, zorder=zorder + 1, **IPA_FONT)


# ═════════════════════════════════════════════════════════════════════════
#  PHASE LABELS
# ═════════════════════════════════════════════════════════════════════════
phases = [
    (0.8,   "1. Produce"),
    (4.55,  "2. Accumulate"),
    (8.05,  "3. Evaluate"),
    (11.55, "4. Update"),
]
for px, plabel in phases:
    ax.text(px, 5.10, plabel, ha="center", va="center", fontsize=9,
            fontweight="bold", color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F2F2F2",
                      ec="#CCCCCC", lw=0.5))


# ═════════════════════════════════════════════════════════════════════════
#  1 — SOCIAL GRAPH  (shifted left ~1cm in data coords)
# ═════════════════════════════════════════════════════════════════════════
fgx, fgy = 1.4, 2.30
agent_circle(fgx, fgy, r=0.34, label="$a_i$", color=C_FOCAL,
             fontsize=10, bold=True)

nbr_positions = [
    (-0.35, 3.60, "$a_1$"),
    (-0.35, 2.30, "$a_2$"),
    (-0.35, 1.00, "$a_3$"),
    (1.40,  3.90, "$a_4$"),
    (1.40,  0.70, "$a_5$"),
]
for nx, ny, lab in nbr_positions:
    agent_circle(nx, ny, r=0.25, label=lab, fontsize=7.5)
    fancy_arrow((nx, ny), (fgx, fgy), color=C_EDGE, lw=1.0,
                rad=0.0, shrinkA=11, shrinkB=15, style="-|>")


# ═════════════════════════════════════════════════════════════════════════
#  Box geometry — three equal boxes, tighter to graph
# ═════════════════════════════════════════════════════════════════════════
box_w = 3.20
box_h = 3.80
box_y = 0.40
box_gap = 0.45

bx1 = 2.85                       # shifted left (was 3.50)
bx2 = bx1 + box_w + box_gap
bx3 = bx2 + box_w + box_gap


# ═════════════════════════════════════════════════════════════════════════
#  Arrow: graph → Inbox
# ═════════════════════════════════════════════════════════════════════════
fancy_arrow((fgx + 0.37, fgy), (bx1, fgy),
            color=C_ARROW, lw=1.3, shrinkA=2, shrinkB=2)


# ═════════════════════════════════════════════════════════════════════════
#  2 — INBOX
# ═════════════════════════════════════════════════════════════════════════
rbox(bx1, box_y, box_w, box_h, fc=C_INBOX, ec="#D4B87A")
ax.text(bx1 + box_w / 2, box_y - 0.28, "Inbox",
        ha="center", va="top", fontsize=9, fontweight="bold",
        color="#8B6914")

# 2 utterances per agent, grouped by source; 3 agents shown + trailing dots
inbox_rows = [
    ["source", "lexeme",   "slot", "form"],
    ["$a_1$",  "p\u02BCepn",      "0",  "p\u02BCepn+\u0268\u0259"],
    ["$a_1$",  "w\u02BCuff",      "2",  "w\u02BCuff+\u0259t"],
    ["$a_2$",  "\u03B8\u02BCybj", "0",  "\u03B8\u02BCybj+\u0259"],
    ["$a_2$",  "f\u02BC\u0153fh", "1",  "f\u02BC\u0153fh+\u0259s"],
    ["$a_3$",  "p\u02BCepn",      "1",  "p\u02BCepn+\u0268s"],
    ["$a_3$",  "w\u02BCuff",      "0",  "w\u02BCuff+\u0259"],
]
inbox_cw = [0.55, 0.68, 0.48, 0.98]
inbox_rh = 0.30
inbox_table_y = box_y + 0.95
table(bx1 + 0.18, inbox_table_y, inbox_rows, inbox_cw,
      rh=inbox_rh, fs=5.8)

# trailing dots below the table
dots_y = inbox_table_y - 0.22
tbl_x0 = bx1 + 0.18
for j, cw_j in enumerate(inbox_cw):
    cx = tbl_x0 + sum(inbox_cw[:j]) + cw_j / 2
    ax.text(cx, dots_y, ".", ha="center", va="center",
            fontsize=7, color="#999999", **IPA_FONT)
    ax.text(cx, dots_y - 0.15, ".", ha="center", va="center",
            fontsize=7, color="#999999", **IPA_FONT)
    ax.text(cx, dots_y - 0.30, ".", ha="center", va="center",
            fontsize=7, color="#999999", **IPA_FONT)


# ═════════════════════════════════════════════════════════════════════════
#  3 — ADOPTION  (plain Bernoulli)
# ═════════════════════════════════════════════════════════════════════════
rbox(bx2, box_y, box_w, box_h, fc=C_ADOPT, ec="#9575CD")
ax.text(bx2 + box_w / 2, box_y - 0.28, "Adoption (Bernoulli)",
        ha="center", va="top", fontsize=9, fontweight="bold",
        color="#5E35B1")

adopt_cx = bx2 + box_w / 2
adopt_lines = [
    ("For each token in the inbox,",                      3.35, "normal"),
    (r"with probability $p$,",                            2.90, "normal"),
    ("adopt the token into the",                          2.45, "normal"),
    ("lexicon at the corresponding",                      2.00, "normal"),
    ("lexeme and slot position.",                          1.55, "normal"),
]
for txt, yy, wt in adopt_lines:
    ax.text(adopt_cx, yy, txt, ha="center", va="center",
            fontsize=7, fontweight=wt, color="#4A148C")


# ═════════════════════════════════════════════════════════════════════════
#  4 — LEXICON
# ═════════════════════════════════════════════════════════════════════════
rbox(bx3, box_y, box_w, box_h, fc=C_LEXICON, ec="#66BB6A")
ax.text(bx3 + box_w / 2, box_y - 0.28, "Lexicon",
        ha="center", va="top", fontsize=9, fontweight="bold",
        color="#2E7D32")

lex_rows = [
    ["",                "0",                         "1",                        "2"],
    ["p\u02BCepn",      "p\u02BCepn+\u0268\u0259",  "p\u02BCepn+\u0268s",       "p\u02BCepn+\u0268t"],
    ["\u03B8\u02BCybj", "\u03B8\u02BCybj+\u0259",   "\u03B8\u02BCybj+\u0259s",  "\u03B8\u02BCybj+\u0259t"],
    ["w\u02BCuff",      "w\u02BCuff+\u0259",         "w\u02BCuff+\u0259s",       "w\u02BCuff+\u0259t"],
    ["f\u02BC\u0153fh", "f\u02BC\u0153fh+\u0259",    "f\u02BC\u0153fh+\u0259s",  "f\u02BC\u0153fh+\u0259t"],
]
lex_cw = [0.60, 0.78, 0.78, 0.78]
lex_rh = 0.34
ltx = bx3 + 0.12
lty = box_y + 1.10
# highlight two cells being overwritten:
#   θʼybj slot 0  (row 2, col 1)
#   wʼuff slot 2  (row 3, col 3)
table(ltx, lty, lex_rows, lex_cw, rh=lex_rh,
      highlight={(2, 1), (3, 3)}, fs=5.8)

# Red overwrite annotation 1: θʼybj+ə  above table → row 2, col 1
cell1_cx = ltx + lex_cw[0] + lex_cw[1] / 2
top_of_table = lty + len(lex_rows) * lex_rh

fancy_arrow((cell1_cx, top_of_table + 0.55),
            (cell1_cx, top_of_table + 0.04),
            color=C_RED, lw=1.4, shrinkA=2, shrinkB=2, zorder=10)
ax.text(cell1_cx, top_of_table + 0.62,
        "\u03B8\u02BCybj+\u0259",
        ha="center", va="bottom", fontsize=6.5, color=C_RED,
        fontweight="bold", **IPA_FONT,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_RED,
                  lw=0.6), zorder=10)

# Red overwrite annotation 2: wʼuff+ət  above table → row 3, col 3
cell2_cx = ltx + lex_cw[0] + lex_cw[1] + lex_cw[2] + lex_cw[3] / 2
fancy_arrow((cell2_cx, top_of_table + 0.55),
            (cell2_cx, top_of_table + 0.04),
            color=C_RED, lw=1.4, shrinkA=2, shrinkB=2, zorder=10)
ax.text(cell2_cx, top_of_table + 0.62,
        "w\u02BCuff+\u0259t",
        ha="center", va="bottom", fontsize=6.5, color=C_RED,
        fontweight="bold", **IPA_FONT,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_RED,
                  lw=0.6), zorder=10)


# ── save ─────────────────────────────────────────────────────────────────
fig.tight_layout(pad=0.3)
for fmt in ("pdf", "png"):
    fig.savefig(f"figures/agent_adoption_diagram.{fmt}",
                bbox_inches="tight", facecolor=C_BG, dpi=300)
    print(f"Saved \u2192 figures/agent_adoption_diagram.{fmt}")
plt.close(fig)
