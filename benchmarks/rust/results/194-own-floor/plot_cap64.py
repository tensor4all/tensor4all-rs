"""Cap 32, cap 64 and no cap in Method C's own inverse with the budget floor at 3e-4, s1 (tensor4all-meta#194)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
D = os.path.dirname(os.path.abspath(__file__)); T1, T2 = "#191919", "#666666"; d = json.load(open(D + "/cap64.json"))[:6]
L = {"32": "cap 32", "64": "cap 64", "none": "no cap"}
fig = plt.figure(figsize=(15, 7.8), layout="constrained"); g = fig.add_gridspec(2, 3, height_ratios=(1, 2.1))
def style(ax, t, x="", y=""):
    ax.set_title(t, fontsize=10, color=T1, loc="left"); ax.set_xlabel(x, color=T2, fontsize=9); ax.set_ylabel(y, color=T2, fontsize=9); ax.tick_params(colors=T2, labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ax = fig.add_subplot(g[0, :]); y = [6.2, 5.2, 4.2, 2.6, 1.6, .6]; left = np.zeros(6)
for key, c, n in (("level0", "#2a78d6", "Level 0"), ("height0", "#eda100", "height 0: split and join the images"), ("later", "#4a3aa7", "later merges"), ("measure", "#1baf7a", "error check")):
    v = np.array([r[key] for r in d]); ax.barh(y, v, left=left, color=c, height=.72, edgecolor="white", linewidth=1, label=n); left += v
for q, r, e in zip(y, d, left): ax.annotate(f"{r['total']:.0f} s", (e, q), textcoords="offset points", xytext=(5, -3), fontsize=9, color=T1)
ax.set_yticks(y, [f"R = {r['R']}, {L[r['cap']]}" for r in d]); ax.set_xlim(0, 190); style(ax, "Inverse time with the budget floor at 3e-4", "seconds"); ax.legend(frameon=False, fontsize=8, loc="upper right")
x = np.linspace(0, 2, 1601); xi = 2 * (np.cos(np.pi * x)[None] + np.cos(np.pi * x)[:, None]) + 1; m = LinearSegmentedColormap.from_list("b", ["#f7fafe", "#c3daf6", "#5f9de6"])
for c, r in enumerate(d[3:]):
    ax = fig.add_subplot(g[1, c]); ax.pcolormesh(x, x, 1 / np.hypot(xi, np.pi * .003125), cmap=m, norm=LogNorm(.2, 102), shading="nearest", rasterized=True)
    ax.add_collection(LineCollection([[(p * 2 / 2**a, q * 2 / 2**b), ((p + 1) * 2 / 2**a, q * 2 / 2**b), ((p + 1) * 2 / 2**a, (q + 1) * 2 / 2**b), (p * 2 / 2**a, (q + 1) * 2 / 2**b), (p * 2 / 2**a, q * 2 / 2**b)] for a, p, b, q, *_ in r["rows"]], colors="#222222", linewidths=.5))
    ax.contour(x, x, xi, levels=[0], colors=["#e8590c"], linewidths=1.3); ax.set(xlim=(0, 2), ylim=(0, 2), aspect="equal"); style(ax, f"R = 13, {L[r['cap']]}: {r['patches']} k patches, max bond {r['final_bond']}", "kx / π", "ky / π")
fig.savefig(D + "/own-floor-cap64.png", dpi=120)
