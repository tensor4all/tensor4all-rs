"""The 50% floor against the current budget at three sizes (tensor4all-meta#194)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); T, T2, G = "#191919", "#666666", "#e6e6e6"; d = json.load(open(D + "/floor-scaling.json")); q = {r: json.load(open(f"{D}/floor-term-{r}.json")) for r in (11, 12, 13)}
def style(ax, t, x, y):
    ax.set_title(t, fontsize=10, color=T, loc="left"); ax.set_xlabel(x, color=T2, fontsize=9); ax.set_ylabel(y, color=T2, fontsize=9); ax.grid(color=G, lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=T2, labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig, a = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained"); C = {11: "#86b6ef", 12: "#2a78d6", 13: "#104281"}
for ax, n, t in ((a[0], "current", "Current budget: max bond by height"), (a[1], "floor", "50% floor: max bond by height")):
    for r, c in C.items(): ax.plot(d[f"{r}-{n}"]["bonds"], color=c, lw=2, marker="o", ms=4, label=f"R = {r}, T = {d[f'{r}-{n}']['T']:g}")
    style(ax, t, "merge height", "bond"); ax.legend(frameon=False, fontsize=8); ax.set_ylim(0)
x = [11, 12, 13]
for v, c, l in (([d[f"{r}-current"]["peak"] for r in x], "#2a78d6", "max bond, current budget"), ([d[f"{r}-floor"]["peak"] for r in x], "#1baf7a", "max bond, 50% floor"), ([q[r]["ranks"]["G"][1] for r in x], "#eb6834", "exact rank of the largest floor term")):
    a[2].semilogy(x, v, color=c, lw=2, marker="o", ms=6, label=l, base=2)
    for i, j in zip(x, v): a[2].annotate(j, (i, j), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=T2)
a[2].set_xticks(x); a[2].set_yticks([16, 32, 64, 128, 256, 512], [16, 32, 64, 128, 256, 512]); a[2].set_ylim(12, 700); style(a[2], "Largest bond against R (T halves per step)", "R", "bond or rank"); a[2].legend(frameon=False, fontsize=8, loc="upper left")
fig.savefig(D + "/floor-scaling.png", dpi=130)
