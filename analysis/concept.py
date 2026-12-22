"""Fig. 1 (areas, internal and boundary variables) and Fig. 2 (the two sweeps)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
T = {1: ("#e3e3e3", "#555555"), 2: ("#cfe3f6", "#0b4f9e"), 3: ("#fbe6bf", "#a86a00"), 4: ("#cdeee2", "#00694d")}


def zone(ax, x, y, w, h, a, lab, lx, ly, ha="left"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25", fc=T[a][0], ec=T[a][1], lw=1, ls="--", zorder=0))
    ax.text(lx, ly, lab, color=T[a][1], fontsize=8, weight="bold", ha=ha, va="center")


def line(ax, p, q, **k):
    ax.plot([p[0], q[0]], [p[1], q[1]], color="k", lw=1.2, zorder=1, **k)


def bus(ax, p, border=False, label=None, dy=.32):
    ax.plot(*p, "o", ms=5.5 if not border else 7.5, mfc="k" if not border else "#d62728", mec="k" if not border else "#7a0000", zorder=3)
    if label:
        ax.text(p[0], p[1] + dy, label, ha="center", va="center", fontsize=7)


fig, ax = plt.subplots(figsize=(6.0, 3.15))
ax.set_xlim(0, 12.6); ax.set_ylim(0, 6.4); ax.axis("off"); ax.set_aspect("equal")
zone(ax, .15, 2.35, 4.35, 2.1, 1, "Area 1 (processor 1)", .3, 4.72)
zone(ax, 5.15, 3.75, 3.35, 2.1, 2, "Area 2 (processor 2)", 5.2, 6.12)
zone(ax, 5.15, .35, 3.35, 2.1, 3, "Area 3 (processor 3)", 5.2, .1)
zone(ax, 9.15, 3.75, 3.3, 2.1, 4, "Area 4 (processor 4)", 9.2, 6.12)
ax.add_patch(Circle((.55, 3.4), .22, fc="w", ec="k", lw=1.1, zorder=3)); ax.text(.55, 3.4, "~", ha="center", va="center", fontsize=9, zorder=4)
P = [(1.3, 3.4), (2.3, 3.4), (3.2, 3.4), (4.1, 3.4)]
line(ax, (.77, 3.4), P[-1]); [bus(ax, p) for p in P[:2]]
bus(ax, (2.3, 2.7)); line(ax, (2.3, 3.4), (2.3, 2.7))
bus(ax, P[2]); bus(ax, P[3], True, "bus $i$", .42)
# area 2
A2 = [(5.6, 4.8), (6.5, 4.8), (7.3, 4.8), (8.1, 4.8)]
ax.plot([4.1, 4.75, 4.75, 8.1], [3.4, 3.4, 4.8, 4.8], "k", lw=1.2, zorder=1)
[bus(ax, p) for p in A2[:3]]; bus(ax, A2[3], True, "bus $j$", .42); bus(ax, (6.5, 4.1)); line(ax, (6.5, 4.8), (6.5, 4.1))
# area 3
A3 = [(5.6, 1.4), (6.5, 1.4), (7.3, 1.4), (8.1, 1.4)]
ax.plot([4.75, 4.75, 8.1], [3.4, 1.4, 1.4], "k", lw=1.2, zorder=1); [bus(ax, p) for p in A3]; bus(ax, (7.3, .75)); line(ax, (7.3, 1.4), (7.3, .75))
# area 4
A4 = [(9.6, 4.8), (10.5, 4.8), (11.4, 4.8)]
line(ax, (8.1, 4.8), A4[-1]); [bus(ax, p) for p in A4]; bus(ax, (10.5, 4.1)); line(ax, (10.5, 4.8), (10.5, 4.1)); bus(ax, (12.1, 4.8)); line(ax, A4[-1], (12.1, 4.8))
# legend
ax.plot(.4, 1.6, "o", ms=5.5, color="k"); ax.text(.7, 1.6, "internal bus", va="center", fontsize=7.5)
ax.plot(.4, .85, "o", ms=7.5, mfc="#d62728", mec="#7a0000"); ax.text(.7, .85, "boundary bus: bus of the\nparent area where a\nchild area is connected", va="center", fontsize=7.5)
ax.annotate("", (9.5, 4.55), (8.2, 4.55), arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=1.3))
ax.text(8.85, 3.3, r"$\mathbf{V}_4^{B}$ = voltage of bus $j$" + "\n" + r"$\mathbf{I}_4^{B}$ = current entering area 4", ha="left", va="center", fontsize=7.5)
ax.text(8.85, 2.2, r"Area 2: parent $p(2)=1$" + "\n" + r"            children $\mathcal{C}_2=\{4\}$", ha="left", va="center", fontsize=7.5, color=T[2][1])
fig.savefig(f"{OUT}/fig_areas.png"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.7))
pos = {1: (5, 8.0), 2: (2.3, 4.7), 3: (7.7, 4.7), 4: (2.3, 1.2)}
for ax, up in zip(axes, (True, False)):
    ax.set_xlim(0, 10); ax.set_ylim(0, 9.4); ax.axis("off")
    for a, (x, y) in pos.items():
        ax.add_patch(FancyBboxPatch((x - 1.75, y - .55), 3.5, 1.2, boxstyle="round,pad=0,rounding_size=0.2", fc=T[a][0], ec=T[a][1], lw=1))
        ax.text(x, y + .05, f"Processor {a}", ha="center", va="center", fontsize=7, weight="bold", color=T[a][1])
    for c, p in ((2, 1), (3, 1), (4, 2)):
        (x0, y0), (x1, y1) = pos[c], pos[p]
        s = {2: -.9, 3: .9, 4: 0}[c]
        a, b = (x0, y0 + .7), (x1 + s, y1 - .6)
        if not up:
            a, b = b, a
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.5, color="#0b4f9e" if up else "#d62728"))
        mx, my = (x0 + x1 + s) / 2, (y0 + y1) / 2 + .05
        t = rf"$\mathbf{{I}}_{c}^{{B}},\ \mathbf{{G}}_{c},\ \mu$" if up else rf"$\mathbf{{V}}_{c}^{{B}}$"
        if c == 3: ax.text(mx + .35, my, t, fontsize=8, va="center", ha="left")
        elif c == 4: ax.text(mx + .25, my, t, fontsize=8, va="center", ha="left")
        else: ax.text(mx - .35, my, t, fontsize=8, va="center", ha="right")
    ax.set_title("(a) Upstream sweep: child to parent" if up else "(b) Downstream sweep: parent to child", fontsize=8.5)
fig.tight_layout(w_pad=.5)
fig.savefig(f"{OUT}/fig_sweeps.png"); plt.close(fig)
