"""
Generate a diagram of the three adoption policies used in the paper:

    (a) Bernoulli
    (b) Degree-scaled
    (c) Cumulative  (argmax over inbox mass per cell)

All three panels process the same focal-cell inbox so the contrast between
the methods is direct.  The inbox is deliberately constructed so that the
three methods can pick *different* winners:

   • a₁ (deg = 5) sends a rare form  X = kʼolm+əs.
   • a₂–a₄ (deg = 1) each send the common form  Y = θʼuθd+əs.

Plausible outcomes:
   • Bernoulli   (low p)    — most realisations leave the cell unchanged
   • Degree-scaled          — the high-degree sender drives the cell to X
   • Cumulative (argmax)    — the majority form Y wins deterministically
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

IPA_FONT = {"family": "DejaVu Serif"}

# ── colours ──────────────────────────────────────────────────────────────
C_BG       = "#FFFFFF"
C_ARROW    = "#555555"
C_INBOX    = "#FDF5E6"
C_OUTCOME  = "#E8F5E9"
C_MECH     = "#FFFFFF"
C_PANEL_A  = "#E3F2FD"      # Bernoulli       — light blue
C_PANEL_B  = "#FFF3E0"      # Degree-scaled   — light orange
C_PANEL_C  = "#EDE7F6"      # Cumulative      — light purple
C_PANEL_E  = "#CCCCCC"
C_GREEN    = "#2E7D32"
C_RED      = "#C0392B"
C_CHANGE   = "#0D47A1"      # outcome form colour when changed
C_NOCHANGE = "#777777"      # outcome form colour when unchanged

# ── focal cell and shared inbox ──────────────────────────────────────────
FOCAL_LEXEME  = "θʼybj"
FOCAL_SLOT    = "1"
LISTENER_FORM = "θʼybj+əs"

FORM_X = "kʼolm+əs"          # rare form, high-degree sender
FORM_Y = "θʼuθd+əs"          # common form, low-degree senders

# Each token: (sender, degree, form)
INBOX_TOKENS = [
    ("$a_1$", 5, FORM_X),
    ("$a_2$", 1, FORM_Y),
    ("$a_3$", 1, FORM_Y),
    ("$a_4$", 1, FORM_Y),
]

# ── geometry ─────────────────────────────────────────────────────────────
INBOX_X    = 0.35
INBOX_W    = 3.10
MECH_X     = INBOX_X + INBOX_W + 0.70
MECH_W     = 3.80
RESULT_X   = MECH_X + MECH_W + 0.70
RESULT_W   = 2.60
PANEL_W    = RESULT_X + RESULT_W + 0.35

ROW_H      = 3.40
ROW_GAP    = 0.55
TITLE_BAR  = 0.80           # top of panel reserved for the short title
                            # (extra space puts the title clear of the boxes)

# panel y positions (bottom-of-panel)
y_C = 0.0
y_B = y_C + ROW_H + ROW_GAP
y_A = y_B + ROW_H + ROW_GAP

X_MIN = -0.20
X_MAX = PANEL_W + 0.20
Y_MIN = -0.50
Y_MAX = y_A + ROW_H + 0.20

fig_w = 9.5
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
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10",
                       fc=fc, ec=ec, lw=lw, zorder=1)
    ax.add_patch(b)


def fancy_arrow(xy0, xy1, color=C_ARROW, lw=1.3,
                mutation_scale=12, shrinkA=2, shrinkB=2, zorder=3):
    a = FancyArrowPatch(xy0, xy1, arrowstyle="-|>",
                        color=color, lw=lw,
                        shrinkA=shrinkA, shrinkB=shrinkB,
                        mutation_scale=mutation_scale, zorder=zorder)
    ax.add_patch(a)


def draw_inbox(x_left, y_bottom, w, h):
    panel_box(x_left, y_bottom, w, h, fc=C_INBOX, ec="#D4B87A")
    ax.text(x_left + w / 2, y_bottom + h - 0.16,
            f"Inbox for ({FOCAL_LEXEME}, slot {FOCAL_SLOT})",
            ha="center", va="top", fontsize=7.5, fontweight="bold",
            color="#8B6914", zorder=9, **IPA_FONT)

    cw = [0.50, 0.40, w - 1.10]
    rh = 0.32
    tx = x_left + 0.10
    ty = y_bottom + h - 0.42

    headers = ["sender", "deg", "form"]
    for j, hh in enumerate(headers):
        xx = tx + sum(cw[:j])
        r = plt.Rectangle((xx, ty - rh), cw[j], rh,
                          fc="#D5D5D5", ec="#BBBBBB", lw=0.4, zorder=5)
        ax.add_patch(r)
        ax.text(xx + cw[j] / 2, ty - rh / 2, hh,
                ha="center", va="center", fontsize=6.5,
                fontweight="bold", color="#222222", zorder=6)

    for i, (snd, deg, form) in enumerate(INBOX_TOKENS):
        yy = ty - (i + 2) * rh
        for j, val in enumerate([snd, str(deg), form]):
            xx = tx + sum(cw[:j])
            r = plt.Rectangle((xx, yy), cw[j], rh,
                              fc="white", ec="#BBBBBB", lw=0.4, zorder=5)
            ax.add_patch(r)
            ax.text(xx + cw[j] / 2, yy + rh / 2, val,
                    ha="center", va="center", fontsize=6.5,
                    color="#222222", zorder=6, **IPA_FONT)


def draw_panel(y_base, *, label, title,
               mech_render, outcome_form, outcome_changed):
    # short title in the top strip
    ax.text(0.30, y_base + ROW_H - 0.28,
            f"({label}) {title}",
            ha="left", va="top", fontsize=11, fontweight="bold",
            color="#333333", zorder=9)

    inner_h = ROW_H - TITLE_BAR - 0.25
    inner_y = y_base + 0.25

    # Inbox
    draw_inbox(INBOX_X, inner_y, INBOX_W, inner_h)

    # Mechanism box
    panel_box(MECH_X, inner_y, MECH_W, inner_h, fc=C_MECH, ec="#999999")
    ax.text(MECH_X + MECH_W / 2, inner_y + inner_h - 0.16,
            "Mechanism", ha="center", va="top", fontsize=7.5,
            fontweight="bold", color="#333333", zorder=9)
    mech_render(MECH_X, inner_y, MECH_W, inner_h)

    # Arrows
    ay = inner_y + inner_h / 2
    fancy_arrow((INBOX_X + INBOX_W + 0.10, ay), (MECH_X - 0.10, ay))
    fancy_arrow((MECH_X + MECH_W + 0.10, ay), (RESULT_X - 0.10, ay))

    # Result box
    panel_box(RESULT_X, inner_y, RESULT_W, inner_h,
              fc=C_OUTCOME, ec="#66BB6A")
    ax.text(RESULT_X + RESULT_W / 2, inner_y + inner_h - 0.16,
            "Cell after update", ha="center", va="top",
            fontsize=7.5, fontweight="bold", color=C_GREEN, zorder=9)
    form_color = C_CHANGE if outcome_changed else C_NOCHANGE
    ax.text(RESULT_X + RESULT_W / 2, inner_y + inner_h / 2 + 0.10,
            outcome_form, ha="center", va="center",
            fontsize=10.5, color=form_color, fontweight="bold",
            **IPA_FONT)
    if not outcome_changed:
        ax.text(RESULT_X + RESULT_W / 2, inner_y + inner_h / 2 - 0.25,
                "(unchanged)", ha="center", va="center",
                fontsize=7, color=C_NOCHANGE, fontstyle="italic")


# ── mechanism renderers ──────────────────────────────────────────────────
def render_bernoulli(x, y, w, h):
    cx = x + w / 2
    line_y = y + h - 0.55
    for txt, fs, col, style in [
        (r"For each token, with prob. $p$,",       7.5, "#222222", "normal"),
        (r"if heard form $\neq$ current,",         7.5, "#222222", "normal"),
        (r"adopt independently.",                  7.5, "#222222", "normal"),
    ]:
        ax.text(cx, line_y, txt, ha="center", va="center",
                fontsize=fs, color=col, fontstyle=style)
        line_y -= 0.30


def render_degree(x, y, w, h):
    cx = x + w / 2
    line_y = y + h - 0.55
    ax.text(cx, line_y,
            r"$p_{\mathrm{eff}}(j) = \min(\,1,\ p\cdot\deg(j)\,)$",
            ha="center", va="center", fontsize=8.5, color="#222222")
    line_y -= 0.55     # gap between formula and the table

    rows = [
        ("$a_1$", "deg 5", "1.0"),
        ("$a_2$", "deg 1", "0.2"),
        ("$a_3$", "deg 1", "0.2"),
        ("$a_4$", "deg 1", "0.2"),
    ]
    cw = [0.42, 0.52, 0.42]
    rh = 0.24
    # shift the four rows slightly left so we can place "With p = 0.2"
    # to the right of the table.
    SHIFT_LEFT = 0.55
    tx = cx - sum(cw) / 2 - SHIFT_LEFT
    for i, (a, d, p) in enumerate(rows):
        yy = line_y - (i + 0.5) * rh
        bold = "bold" if a == "$a_1$" else "normal"
        for j, val in enumerate([a, d, p]):
            xx = tx + sum(cw[:j])
            ax.text(xx + cw[j] / 2, yy, val,
                    ha="center", va="center", fontsize=6.5,
                    color="#222222", fontweight=bold)

    # "With p = 0.2" annotation on the right, aligned with the a_2 row
    # (which sits at the vertical centre of the table).
    label_x = tx + sum(cw) + 0.25
    label_y = line_y - 1.5 * rh
    ax.text(label_x, label_y, r"With $p = 0.2$",
            ha="left", va="center", fontsize=7.5,
            color="#444444", fontstyle="italic")


def render_cumulative(x, y, w, h):
    cx = x + w / 2
    line_y = y + h - 0.55
    ax.text(cx, line_y, "Total number of times form is heard:",
            ha="center", va="center", fontsize=7.5, color="#222222")
    line_y -= 0.50

    rows = [
        (FORM_Y, "3   ($a_2, a_3, a_4$)", True),
        (FORM_X, "1   ($a_1$)",            False),
    ]
    cw = [1.10, 1.65]
    rh = 0.32
    tx = cx - sum(cw) / 2
    for i, (form, support, is_max) in enumerate(rows):
        yy = line_y - i * rh
        fc = "#E8F5E9" if is_max else "white"
        for j, val in enumerate([form, support]):
            xx = tx + sum(cw[:j])
            r = plt.Rectangle((xx, yy - rh / 2 + 0.03),
                              cw[j], rh - 0.06,
                              fc=fc, ec="#BBBBBB", lw=0.4, zorder=5)
            ax.add_patch(r)
            ax.text(xx + cw[j] / 2, yy, val,
                    ha="center", va="center", fontsize=6.5,
                    color="#222222", zorder=6,
                    fontweight="bold" if is_max else "normal", **IPA_FONT)
    line_y -= 2 * rh + 0.10
    ax.text(cx, line_y, "Adopt the most common form.",
            ha="center", va="center", fontsize=7.5, color=C_GREEN,
            fontweight="bold")


# ── render the three panels ──────────────────────────────────────────────
draw_panel(
    y_A, label="a", title="Bernoulli",
    mech_render=render_bernoulli,
    outcome_form=LISTENER_FORM,
    outcome_changed=False,
)

draw_panel(
    y_B, label="b", title="Degree-scaled",
    mech_render=render_degree,
    outcome_form=FORM_X,
    outcome_changed=True,
)

draw_panel(
    y_C, label="c", title="Cumulative",
    mech_render=render_cumulative,
    outcome_form=FORM_Y,
    outcome_changed=True,
)


# ── save ─────────────────────────────────────────────────────────────────
fig.tight_layout(pad=0.3)
out_dir = Path(__file__).resolve().parent
for fmt in ("pdf", "png"):
    out_path = out_dir / f"adoption_methods_diagram.{fmt}"
    fig.savefig(out_path, bbox_inches="tight", facecolor=C_BG, dpi=300)
    print(f"Saved → {out_path}")
plt.close(fig)
