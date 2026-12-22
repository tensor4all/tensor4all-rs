"""The 50% budget floor in Method C's own inverse, s1, R = 12 (tensor4all-meta#194)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
D = os.path.dirname(os.path.abspath(__file__)); T1, T2, G = "#191919", "#666666", "#e6e6e6"; d = json.load(open(D + "/summary.json"))
fig = plt.figure(figsize=(15, 9.4), layout="constrained"); g = fig.add_gridspec(2, 3, height_ratios=(1, 1.15))
names = ["current, 1e-4", "current, 3e-4", "floor, 1e-4", "floor, 3e-4"]; C = ["#2a78d6", "#86b6ef", "#1baf7a", "#eda100"]
def style(ax, t, x="", y=""):
    ax.set_title(t, fontsize=10, color=T1, loc="left"); ax.set_xlabel(x, color=T2, fontsize=9); ax.set_ylabel(y, color=T2, fontsize=9); ax.tick_params(colors=T2, labelsize=8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
for c, (k, t) in enumerate((("cap", "Cap 32 with sibling joins: inverse time (s)"), ("free", "No cap: inverse time (s)"))):
    ax = fig.add_subplot(g[0, c]); v = [r["total"] for r in d[k]]; ax.barh(names[::-1], v[::-1], color=C[::-1], height=.6); style(ax, t)
    for i, q in enumerate(v[::-1]): ax.annotate(f"{q:.0f}", (q, i), textcoords="offset points", xytext=(4, -3), fontsize=9, color=T1)
    ax.set_xlim(0, max(v) * 1.12)
ax = fig.add_subplot(g[0, 2])
for r, c, n in zip(d["cap"], C, names): ax.semilogy(r["boxes"], color=c, lw=2, marker="o", ms=4, label=n)
style(ax, "Cap 32 with joins: k boxes made at each height", "merge height (16 = root)", "boxes"); ax.grid(color=G, lw=.8); ax.legend(frameon=False, fontsize=8)
x = np.linspace(0, 2, 1201); xi = 2 * (np.cos(np.pi * x)[None] + np.cos(np.pi * x)[:, None]) + 1; m = LinearSegmentedColormap.from_list("b", ["#f7fafe", "#c3daf6", "#5f9de6"])
for c, (rows, t) in enumerate(((d["input_rows"], "Original input"), (d["cap"][0]["rows"], "Recovered, current budget, 1e-4"), (d["cap"][3]["rows"], "Recovered, floor, 3e-4"))):
    ax = fig.add_subplot(g[1, c]); ax.pcolormesh(x, x, 1 / np.hypot(xi, np.pi * .00625), cmap=m, norm=LogNorm(.2, 51), shading="nearest", rasterized=True)
    ax.add_collection(LineCollection([[(p * 2 / 2**a, q * 2 / 2**b), ((p + 1) * 2 / 2**a, q * 2 / 2**b), ((p + 1) * 2 / 2**a, (q + 1) * 2 / 2**b), (p * 2 / 2**a, (q + 1) * 2 / 2**b), (p * 2 / 2**a, q * 2 / 2**b)] for a, p, b, q, *_ in rows], colors="#222222", linewidths=.4))
    ax.contour(x, x, xi, levels=[0], colors=["#e8590c"], linewidths=1.3); ax.set(xlim=(0, 2), ylim=(0, 2), aspect="equal"); style(ax, f"{t}: {len(rows):,} k patches", "kx / π", "ky / π")
fig.savefig(D + "/own-floor-R12.png", dpi=120)
