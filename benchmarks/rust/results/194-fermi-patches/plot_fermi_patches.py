"""k patches vs the Fermi surface, s1, R = 12, T = 0.00625 (tensor4all-meta#194).

Left: the 2,108 input patches. Right: the 717 patches of the inverse `32+j`.
Bottom: the same, zoomed. The JSON holds the `input.fermi` and `inverse[0].fermi`
sections of the round-trip report; a row is
[dx, x, dy, y, bond, params, crosses xi = 0, min |xi|, points with |xi| <= pi T].
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

D = os.path.dirname(os.path.abspath(__file__))
sections = json.load(open(os.path.join(D, "fermi-R12-fwd32-inv32+j.json")))
T, TEXT, TEXT2, EDGE, FS = 0.00625, "#191919", "#666666", "#222222", "#e8590c"
cmap = LinearSegmentedColormap.from_list("blue", ["#f7fafe", "#c3daf6", "#5f9de6"])

def outlines(rows):
    segs = []
    for dx, vx, dy, vy, *_ in rows:
        wx, wy = 2 / 2**dx, 2 / 2**dy  # units of pi
        x, y = vx * wx, vy * wy
        segs.append([(x, y), (x + wx, y), (x + wx, y + wy), (x, y + wy), (x, y)])
    return segs

ZOOM = (0.25, 0.5, 0.875, 1.125)
fig, axes = plt.subplots(2, 2, figsize=(11, 11.6), layout="constrained")
titles = ["Original input: 2,108 patches", "Recovered by the inverse (own splits + joins): 717 patches"]
for col, (sec, title) in enumerate(zip(sections.values(), titles)):
    for row, box in enumerate([(0, 2, 0, 2), ZOOM]):
        ax = axes[row, col]
        x = np.linspace(box[0], box[1], 1601)
        y = np.linspace(box[2], box[3], 1601)
        xi = 2 * (np.cos(np.pi * x)[None] + np.cos(np.pi * y)[:, None]) + 1
        im = ax.pcolormesh(x, y, 1 / np.hypot(xi, np.pi * T), cmap=cmap, rasterized=True,
                           norm=LogNorm(0.2, 1 / (np.pi * T)), shading="nearest")
        ax.add_collection(LineCollection(outlines(sec["rows"]), colors=EDGE,
                                         linewidths=0.35 if row == 0 else 0.6))
        ax.contour(x, y, xi, levels=[0], colors=[FS], linewidths=1.3 if row == 0 else 2)
        ax.set(xlim=box[:2], ylim=box[2:], aspect="equal")
        ax.set_xlabel("$k_x/\\pi$", color=TEXT2)
        ax.set_ylabel("$k_y/\\pi$", color=TEXT2)
        ax.tick_params(colors=TEXT2, labelsize=8)
        ax.set_title(title if row == 0 else "Zoom on the dashed box", fontsize=10,
                     color=TEXT, loc="left")
        if row == 0:
            ax.add_patch(plt.Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2],
                                       fill=False, ec=TEXT, lw=1.6, ls="--"))
cb = fig.colorbar(im, ax=axes, location="right", shrink=0.5, pad=0.02)
cb.set_label("analytic $|G(k_x,k_y)|$ (log scale)", color=TEXT2)
cb.ax.tick_params(colors=TEXT2, labelsize=8)
fig.legend(handles=[Line2D([], [], color=FS, lw=2, label="Fermi surface $\\xi_k=0$"),
                    Line2D([], [], color=EDGE, lw=0.8, label="patch boundary")],
           loc="outside lower center", ncols=2, frameon=False, fontsize=9)
fig.suptitle("s1, R = 12, T = 0.00625, forward cap 32: k patches before and after the round trip",
             fontsize=12, color=TEXT)
out = os.path.join(D, "fermi-patches-R12.png")
fig.savefig(out, dpi=170)
print(out)
