"""
plot_transformer_block.py
Horizontal left-to-right TransformerBlock architecture diagram.
Saves to results/transformer_block_architecture.png
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Ellipse

os.makedirs("results", exist_ok=True)

# ── palette ───────────────────────────────────────────────────────────────────
C_INPUT = "#d0e8ff"
C_ATTN  = "#ffd6a5"
C_NORM  = "#caffbf"
C_FFN   = "#fdffb6"
C_DROP  = "#e0c3fc"
C_ADD   = "#ffffff"
C_EDGE  = "#000000"
C_SKIP  = "#333333"
FONT    = "DejaVu Sans"

# ── single scale constant — change only this to resize everything ─────────────
S = 1.0   # base scale (all data units and font sizes derive from this)

# ── layout ────────────────────────────────────────────────────────────────────
CY    = 0.0
BH    = 6.0  * S   # tall regular box
SBH   = 6.0  * S   # layer norm box (same height)
DBH   = 4.5  * S   # dropout box height
GAP   = 0.9  * S   # gap between node edges
CR_X  = 0.7  * S   # circle radius
PAD   = 0.12 * S   # FancyBbox rounding pad

# fonts scale with S too
FS_MAIN  = 20 * S
FS_SUB   = 14 * S
FS_SKIP  = 17  * S
FS_LEG   = 14 * S
LW       = 1.5 * S
AH       = 0.28 * S   # arrowhead half-size

NODES = [
    # key      main label                        sub label                              color    w       h
    ("input",  "Input",                          "(batch, 128, 128)",                   C_INPUT, 8.0*S,  BH ),
    ("attn",   "Multi-Head \nSelf-Attention","8 heads · key_dim=16\ncausal mask", C_ATTN,  14.0*S, BH ),
    ("drop1",  "Dropout",                        "rate = 0.1",                          C_DROP,  6.5*S,  DBH),
    ("add1",   "",                                "",                                    C_ADD,   0.0,    0.0),
    ("norm1",  "Layer Norm",                     "LN(input+attn)\n→ out₁",             C_NORM,  9.5*S,  SBH),
    ("ffn1",   "Dense",                          "128 → 256",                 C_FFN,   7.5*S,  BH ),
    ("ffn2",   "Dense",                          "256 → 128",               C_FFN,   7.5*S,  BH ),
    ("drop2",  "Dropout",                        "rate = 0.1",                          C_DROP,  6.5*S,  DBH),
    ("add2",   "",                                "",                                    C_ADD,   0.0,    0.0),
    ("norm2",  "Layer Norm",                     "LN(out₁+ffn)\n→ out₂",              C_NORM,  9.5*S,  SBH),
    ("output", "Output",                         "(batch, 128, 128)",                   C_INPUT, 8.0*S,  BH ),
]

def half_w(n):
    return CR_X if n[4] == 0.0 else n[4] / 2

# ── place nodes left-to-right ─────────────────────────────────────────────────
cx = {}
cursor = 0.0
for n in NODES:
    hw = half_w(n)
    cx[n[0]] = cursor + hw
    cursor += 2 * hw + GAP

# ── axis limits ───────────────────────────────────────────────────────────────
SKIP_H = 3.5 * S
M_TOP  = SKIP_H + 2.0 * S
M_BOT  = BH / 2 + 3.0 * S
M_X    = 0.5 * S

x_min = -M_X
x_max = cursor - GAP + M_X
y_min = CY - BH / 2 - M_BOT
y_max = CY + BH / 2 + M_TOP

data_w = x_max - x_min
data_h = y_max - y_min

# figure width drives everything; height is derived to give equal data-unit scale
FIG_W = 40.0
FIG_H = FIG_W * (data_h / data_w)

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.axis("off")
ax.set_aspect("equal")
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_facecolor("#ffffff")
fig.patch.set_facecolor("#ffffff")

CR_Y = CR_X   # equal aspect → CR_Y == CR_X

# ── draw helpers ──────────────────────────────────────────────────────────────
def draw_box(key, label, sublabel, color, w, h):
    c = cx[key]
    ax.add_patch(FancyBboxPatch(
        (c - w/2, CY - h/2), w, h,
        boxstyle=f"round,pad={PAD}",
        linewidth=LW, edgecolor=C_EDGE, facecolor=color, zorder=3))

    lines = label.split("\n")
    n_main = len(lines)

    if sublabel:
        sub_lines = sublabel.split("\n")
        n_sub = len(sub_lines)
        total_lines = n_main + n_sub
        # distribute lines evenly across box height
        step = h / (total_lines + 1)
        y_start = CY + h / 2 - step
        for i, ln in enumerate(lines):
            ax.text(c, y_start - i * step, ln,
                    ha="center", va="center",
                    fontsize=FS_MAIN, fontweight="bold",
                    fontfamily=FONT, zorder=4)
        for j, sl in enumerate(sub_lines):
            ax.text(c, y_start - (n_main + j) * step, sl,
                    ha="center", va="center",
                    fontsize=FS_SUB, fontweight="normal",
                    fontfamily=FONT, color="#000000", zorder=4)
    else:
        step = h / (n_main + 1)
        y_start = CY + h / 2 - step
        for i, ln in enumerate(lines):
            ax.text(c, y_start - i * step, ln,
                    ha="center", va="center",
                    fontsize=FS_MAIN, fontweight="bold",
                    fontfamily=FONT, zorder=4)


def draw_circle(key):
    c = cx[key]
    ax.add_patch(Ellipse(
        (c, CY), width=2*CR_X, height=2*CR_Y,
        linewidth=LW, edgecolor=C_EDGE, facecolor=C_ADD, zorder=3))
    ax.text(c, CY, "+",
            ha="center", va="center",
            fontsize=FS_MAIN * 1.2, fontweight="bold",
            fontfamily=FONT, zorder=4)
    ax.text(c, CY - CR_Y - 0.15*S, "Add",
            ha="center", va="top",
            fontsize=FS_SUB, color="#000000",
            fontfamily=FONT, zorder=4)


def h_arrow(x1, x2, color=C_EDGE):
    ax.plot([x1, x2 - AH * 1.8], [CY, CY], color=color, lw=LW,
            solid_capstyle="butt", zorder=2)
    ax.add_patch(plt.Polygon(
        [[x2,           CY],
         [x2 - AH*1.8,  CY - AH*0.55],
         [x2 - AH*1.8,  CY + AH*0.55]],
        closed=True, color=color, zorder=3))


def v_line(x, y1, y2, color=C_SKIP):
    ax.plot([x, x], [y1, y2], color=color, lw=LW,
            solid_capstyle="butt", zorder=2)


def h_line(x1, x2, y, color=C_SKIP):
    ax.plot([x1, x2], [y, y], color=color, lw=LW,
            solid_capstyle="butt", zorder=2)


def down_arrow(x, y_top, y_bot, color=C_SKIP):
    ax.plot([x, x], [y_top, y_bot + AH*1.8], color=color, lw=LW,
            solid_capstyle="butt", zorder=2)
    ax.add_patch(plt.Polygon(
        [[x,             y_bot],
         [x - AH*0.55,   y_bot + AH*1.8],
         [x + AH*0.55,   y_bot + AH*1.8]],
        closed=True, color=color, zorder=3))


# ── draw nodes ────────────────────────────────────────────────────────────────
for n in NODES:
    key, label, sublabel, color, w, h = n
    if w == 0.0:
        draw_circle(key)
    else:
        draw_box(key, label, sublabel, color, w, h)

# ── main horizontal arrows ────────────────────────────────────────────────────
for i in range(len(NODES) - 1):
    src, dst = NODES[i], NODES[i+1]
    h_arrow(cx[src[0]] + half_w(src),
            cx[dst[0]] - half_w(dst))

# ── skip connection 1 : Input ──► add1 ───────────────────────────────────────
SY1   = CY + BH / 2 + SKIP_H
x_in  = cx["input"]
x_ad1 = cx["add1"]
v_line(x_in,  CY + BH  / 2, SY1)
h_line(x_in,  x_ad1,        SY1)
down_arrow(x_ad1, SY1, CY + CR_Y)
ax.text((x_in + x_ad1) / 2, SY1 + 0.2*S,
        "skip connection 1", ha="center", va="bottom",
        fontsize=FS_SKIP, color=C_SKIP, fontfamily=FONT, fontstyle="italic")

# ── skip connection 2 : norm1 ──► add2 ───────────────────────────────────────
SY2   = SY1 - 1.5 * S
x_n1  = cx["norm1"]
x_ad2 = cx["add2"]
v_line(x_n1,  CY + SBH / 2, SY2)
h_line(x_n1,  x_ad2,        SY2)
down_arrow(x_ad2, SY2, CY + CR_Y)
ax.text((x_n1 + x_ad2) / 2, SY2 + 0.2*S,
        "skip connection 2", ha="center", va="bottom",
        fontsize=FS_SKIP, color=C_SKIP, fontfamily=FONT, fontstyle="italic")

# ── legend ────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=C_ATTN,  edgecolor=C_EDGE, label="Attention"),
    mpatches.Patch(facecolor=C_FFN,   edgecolor=C_EDGE, label="Feed-Forward (FFN)"),
    mpatches.Patch(facecolor=C_NORM,  edgecolor=C_EDGE, label="Layer Normalization"),
    mpatches.Patch(facecolor=C_DROP,  edgecolor=C_EDGE, label="Dropout"),
    mpatches.Patch(facecolor=C_ADD,   edgecolor=C_EDGE, label="Residual Add (+)"),
    mpatches.Patch(facecolor=C_INPUT, edgecolor=C_EDGE, label="Input / Output"),
]
ax.legend(handles=legend_items, loc="lower center",
          bbox_to_anchor=(0.5, -0.04), fontsize=FS_LEG,
          framealpha=0.95, edgecolor="#aaaaaa",
          handlelength=2.5, handleheight=2.0, ncol=6)

plt.tight_layout(pad=0.3)
out_path = "results/transformer_block_architecture.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight",
            facecolor="#ffffff", transparent=False)
print(f"Saved → {out_path}")
plt.show()
