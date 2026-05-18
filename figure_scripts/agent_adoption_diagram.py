"""
Generate a diagram of the agent interaction / adoption cycle.

Two stacked pipelines:
  (a) Cell-local Bernoulli adoption — each heard token updates one cell.
  (b) Stem-as-target adoption — tokens whose stem differs from the
      listener's propagate the new stem across the whole paradigm.

Usage:
    python figure_scripts/agent_adoption_diagram.py   # saves PDF + PNG
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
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

IPA_FONT = {"family": "DejaVu Serif"}

# colours
C_AGENT     = "#4878A8"
C_FOCAL     = "#2B5B8A"
C_INBOX     = "#FDF5E6"
C_ADOPT     = "#EDE7F6"
C_LEXICON   = "#E8F5E9"
C_ARROW     = "#555555"
C_RED       = "#C0392B"
C_BG        = "#FFFFFF"
C_EDGE      = "#94B8D4"
C_HL_DIRECT = "#FADBD8"   # heard → cell directly overwritten
C_HL_PROP   = "#FCEAE6"   # propagated by stem-as-target

# ── layout (two stacked rows) ────────────────────────────────────────────
ROW_HEIGHT = 5.6
ROW_GAP    = 1.0
Y_BOT      = 0.0
Y_TOP      = ROW_HEIGHT + ROW_GAP            # = 6.6

X_MIN, X_MAX = -0.9, 14.0
Y_MIN        = -1.05
Y_MAX        = Y_TOP + ROW_HEIGHT            # = 12.2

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


def table(x, y, rows, cw, rh=0.28, highlight=None, prop_highlight=None,
          zorder=6, fs=6.0):
    """Draw a table.  ``highlight`` cells get the strong red shade,
    ``prop_highlight`` cells get the lighter "propagated" shade."""
    hl = highlight or set()
    ph = prop_highlight or set()
    for i, row in enumerate(rows):
        yy = y + (len(rows) - 1 - i) * rh
        for j, cell in enumerate(row):
            xx = x + sum(cw[:j])
            is_hdr = (i == 0)
            fc_ = "#D5D5D5" if is_hdr else "white"
            tc = "#222222"
            tw = "bold" if is_hdr else "normal"
            if (i, j) in hl:
                fc_ = C_HL_DIRECT
                tc = C_RED
                tw = "bold"
            elif (i, j) in ph:
                fc_ = C_HL_PROP
                tc = C_RED
                tw = "bold"
            r = plt.Rectangle((xx, yy), cw[j], rh, fc=fc_, ec="#BBBBBB",
                               lw=0.4, zorder=zorder)
            ax.add_patch(r)
            ax.text(xx + cw[j] / 2, yy + rh / 2, cell,
                    ha="center", va="center", fontsize=fs, color=tc,
                    fontweight=tw, zorder=zorder + 1, **IPA_FONT)


# ═════════════════════════════════════════════════════════════════════════
#  DATA
# ═════════════════════════════════════════════════════════════════════════
#
# The listener's lexicon BEFORE adoption is the "regular" paradigm
#     stem + {+ə, +əs, +ət}.
# The inbox carries three tokens that differ from that:
#   - pʼepn slot 0 ← kʼolm+ɨə   (different STEM)
#   - θʼybj slot 1 ← θʼuθd+əs (different STEM)
#   - wʼuff slot 2 ← wʼuff+ɨt   (same stem, different AFFIX)
# plus one token that already matches the listener and would not be adopted:
#   - fʼœfh slot 0 ← fʼœfh+ə
#
# Under cell-local adoption only the three differing cells change.
# Under stem-as-target the two new-stem tokens propagate across the whole
# paradigm of their lexeme; the same-stem wʼuff token behaves cell-locally.

INBOX_ROWS = [
    ["source", "lexeme",            "slot", "form"],
    ["$a_1$",  "pʼepn",         "0",    "kʼolm+ɨə"],
    ["$a_2$",  "θʼybj",   "1",    "θʼuθd+əs"],
    ["$a_1$",  "wʼuff",         "2",    "wʼuff+ɨt"],
    ["$a_3$",  "fʼœfh",   "0",    "fʼœfh+ə"],
]

LEX_AFTER_CELL = [
    ["",                "0",                            "1",                              "2"],
    ["pʼepn",      "kʼolm+ɨə",      "pʼepn+ɨs",             "pʼepn+ɨt"],
    ["θʼybj", "θʼybj+ə",       "θʼuθd+əs",   "θʼybj+ət"],
    ["wʼuff",      "wʼuff+ə",            "wʼuff+əs",             "wʼuff+ɨt"],
    ["fʼœfh", "fʼœfh+ə",       "fʼœfh+əs",        "fʼœfh+ət"],
]
HL_CELL_DIRECT = {(1, 1), (2, 2), (3, 3)}

LEX_AFTER_STEM = [
    ["",                "0",                            "1",                              "2"],
    ["pʼepn",      "kʼolm+ɨə",      "kʼolm+ɨs",             "kʼolm+ɨt"],
    ["θʼybj", "θʼuθd+ə", "θʼuθd+əs", "θʼuθd+ət"],
    ["wʼuff",      "wʼuff+ə",            "wʼuff+əs",             "wʼuff+ɨt"],
    ["fʼœfh", "fʼœfh+ə",       "fʼœfh+əs",        "fʼœfh+ət"],
]
HL_STEM_DIRECT = {(1, 1), (2, 2), (3, 3)}
HL_STEM_PROP   = {(1, 2), (1, 3), (2, 1), (2, 3)}


# ═════════════════════════════════════════════════════════════════════════
#  DRAW ONE PIPELINE
# ═════════════════════════════════════════════════════════════════════════
def draw_pipeline(y_off, *, mode_title, adopt_lines, mode_color,
                  lex_after, hl_direct, hl_prop=None, show_phase_labels=True):
    fgx, fgy = 1.4, y_off + 2.30

    # 1 — social graph
    agent_circle(fgx, fgy, r=0.34, label="$a_i$", color=C_FOCAL,
                 fontsize=10, bold=True)
    nbr_positions = [
        (-0.35, y_off + 3.60, "$a_1$"),
        (-0.35, y_off + 2.30, "$a_2$"),
        (-0.35, y_off + 1.00, "$a_3$"),
        (1.40,  y_off + 3.90, "$a_4$"),
        (1.40,  y_off + 0.70, "$a_5$"),
    ]
    for nx, ny, lab in nbr_positions:
        agent_circle(nx, ny, r=0.25, label=lab, fontsize=7.5)
        fancy_arrow((nx, ny), (fgx, fgy), color=C_EDGE, lw=1.0,
                    rad=0.0, shrinkA=11, shrinkB=15, style="-|>")

    # column geometry
    box_w  = 3.20
    box_h  = 3.80
    box_y  = y_off + 0.40
    box_gap = 0.45
    bx1 = 2.85
    bx2 = bx1 + box_w + box_gap
    bx3 = bx2 + box_w + box_gap

    if show_phase_labels:
        phases = [
            (0.8,             "1. Produce"),
            (bx1 + box_w / 2, "2. Accumulate"),
            (bx2 + box_w / 2, "3. Evaluate"),
            (bx3 + box_w / 2, "4. Update"),
        ]
        for px, plabel in phases:
            ax.text(px, y_off + 5.10, plabel, ha="center", va="center",
                    fontsize=9, fontweight="bold", color="#333333",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F2F2F2",
                              ec="#CCCCCC", lw=0.5))

    fancy_arrow((fgx + 0.37, fgy), (bx1, fgy),
                color=C_ARROW, lw=1.3, shrinkA=2, shrinkB=2)

    # 2 — inbox
    rbox(bx1, box_y, box_w, box_h, fc=C_INBOX, ec="#D4B87A")
    ax.text(bx1 + box_w / 2, box_y - 0.28, "Inbox",
            ha="center", va="top", fontsize=9, fontweight="bold",
            color="#8B6914")
    inbox_cw = [0.55, 0.68, 0.48, 0.98]
    inbox_rh = 0.30
    inbox_table_y = box_y + 1.55
    table(bx1 + 0.18, inbox_table_y, INBOX_ROWS, inbox_cw,
          rh=inbox_rh, fs=5.8)

    # trailing dots below the table
    dots_y0 = inbox_table_y - 0.22
    tbl_x0 = bx1 + 0.18
    for j, cw_j in enumerate(inbox_cw):
        cx = tbl_x0 + sum(inbox_cw[:j]) + cw_j / 2
        for k in range(4):
            ax.text(cx, dots_y0 - k * 0.15, ".",
                    ha="center", va="center",
                    fontsize=7, color="#999999", **IPA_FONT)

    # 3 — adoption
    rbox(bx2, box_y, box_w, box_h, fc=C_ADOPT, ec="#9575CD")
    ax.text(bx2 + box_w / 2, box_y - 0.28, mode_title,
            ha="center", va="top", fontsize=9, fontweight="bold",
            color=mode_color)
    adopt_cx = bx2 + box_w / 2
    for txt, dy in adopt_lines:
        ax.text(adopt_cx, box_y + dy, txt, ha="center", va="center",
                fontsize=7, color=mode_color)

    # 4 — lexicon
    rbox(bx3, box_y, box_w, box_h, fc=C_LEXICON, ec="#66BB6A")
    ax.text(bx3 + box_w / 2, box_y - 0.28, "Lexicon (after update)",
            ha="center", va="top", fontsize=9, fontweight="bold",
            color="#2E7D32")
    lex_cw = [0.78, 0.78, 0.78, 0.78]
    lex_rh = 0.34
    ltx = bx3 + 0.04
    lty = box_y + 1.10
    table(ltx, lty, lex_after, lex_cw, rh=lex_rh,
          highlight=hl_direct, prop_highlight=hl_prop, fs=5.8)


# ═════════════════════════════════════════════════════════════════════════
#  ADOPTION-MODE DESCRIPTIONS
# ═════════════════════════════════════════════════════════════════════════
ADOPT_LINES_CELL = [
    ("For each token in the inbox,",     3.35),
    (r"with probability $p$,",            2.90),
    ("replace the corresponding",         2.45),
    ("lexicon cell with the heard",       2.00),
    ("form.",                             1.55),
]

ADOPT_LINES_STEM = [
    (r"For each token, with prob. $p$,", 3.50),
    ("adopt the heard form. If its",      3.05),
    ("stem differs from the listener's,", 2.60),
    ("propagate the new stem across",     2.15),
    ("every slot of that lexeme's",       1.70),
    ("paradigm.",                         1.25),
]


# ═════════════════════════════════════════════════════════════════════════
#  RENDER BOTH ROWS
# ═════════════════════════════════════════════════════════════════════════
draw_pipeline(
    Y_TOP,
    mode_title="Adoption (cell-local)",
    adopt_lines=ADOPT_LINES_CELL,
    mode_color="#5E35B1",
    lex_after=LEX_AFTER_CELL,
    hl_direct=HL_CELL_DIRECT,
    show_phase_labels=True,
)

draw_pipeline(
    Y_BOT,
    mode_title="Adoption (stem-as-target)",
    adopt_lines=ADOPT_LINES_STEM,
    mode_color="#5E35B1",
    lex_after=LEX_AFTER_STEM,
    hl_direct=HL_STEM_DIRECT,
    hl_prop=HL_STEM_PROP,
    show_phase_labels=False,
)

# Row labels at the upper-left of each row, well clear of the agent circles
ax.text(-0.55, Y_TOP + 5.10, "(a)", fontsize=12, fontweight="bold",
        color="#333333", ha="center", va="center")
ax.text(-0.55, Y_BOT + 5.10, "(b)", fontsize=12, fontweight="bold",
        color="#333333", ha="center", va="center")

# Thin dashed divider between the two rows
sep_y = Y_TOP - ROW_GAP * 0.50
sep = mlines.Line2D([X_MIN + 0.5, X_MAX - 0.5], [sep_y, sep_y],
                    color="#CCCCCC", lw=0.6, linestyle=(0, (2, 3)))
ax.add_line(sep)

# Legend below the bottom row — distinguishes the two cell shades
leg_y = Y_BOT - 0.70
ax.add_patch(plt.Rectangle((4.50, leg_y - 0.09), 0.26, 0.22,
                           fc=C_HL_DIRECT, ec="#BBBBBB", lw=0.4))
ax.text(4.85, leg_y + 0.02, "heard → cell directly updated",
        ha="left", va="center", fontsize=7.0, color="#333333")
ax.add_patch(plt.Rectangle((8.40, leg_y - 0.09), 0.26, 0.22,
                           fc=C_HL_PROP, ec="#BBBBBB", lw=0.4))
ax.text(8.75, leg_y + 0.02,
        "propagated by stem-as-target",
        ha="left", va="center", fontsize=7.0, color="#333333")

# ── save ─────────────────────────────────────────────────────────────────
fig.tight_layout(pad=0.3)
out_dir = Path(__file__).resolve().parent
for fmt in ("pdf", "png"):
    out_path = out_dir / f"agent_adoption_diagram.{fmt}"
    fig.savefig(out_path, bbox_inches="tight", facecolor=C_BG, dpi=300)
    print(f"Saved → {out_path}")
plt.close(fig)
