"""The 50% floor at three inverse tolerances and three sizes (tensor4all-meta#194)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); T, T2, G = "#191919", "#666666", "#e6e6e6"; d = json.load(open(D + "/floor-scaling-all.json")); x = [11, 12, 13]
S = {"current": ("#2a78d6", "current budget, 1e-4"), "floor": ("#1baf7a", "floor, 1e-4"), "oracle-floor:0.5@3e-4": ("#eda100", "floor, 3e-4"), "oracle-floor:0.5@1e-3": ("#eb6834", "floor, 1e-3")}
def style(ax, t, a, b):
    ax.set_title(t, fontsize=10, color=T, loc="left"); ax.set_xlabel(a, color=T2, fontsize=9); ax.set_ylabel(b, color=T2, fontsize=9); ax.grid(color=G, lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=T2, labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig, a = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained"); K = {11: 1145, 12: 2108, 13: 3938}
for k, (c, l) in S.items():
    v = [d[f"{r}-{k}"]["peak"] for r in x]; a[0].plot(x, v, color=c, lw=2, marker="o", ms=6, label=l)
    a[0].annotate(v[2], (13, v[2]), textcoords="offset points", xytext=(8, -3), fontsize=8, color=T2)
    if k != "current": a[1].plot(d[f"13-{k}"]["bonds"], color=c, lw=2, marker="o", ms=4, label=l)
    a[2].semilogy(x, [sum(d[f"{r}-{k}"]["chi3"]) / K[r] for r in x], color=c, lw=2, marker="o", ms=6, label=l)
a[0].set_yscale("log", base=2); a[0].set_yticks([16, 32, 64, 128, 256, 512], [16, 32, 64, 128, 256, 512]); a[0].set_ylim(14, 1100); a[1].set_ylim(0)
for i in (0, 2): a[i].set_xticks(x)
style(a[0], "Largest retained bond (T halves per step)", "R", "bond"); style(a[1], "Bond by merge height, R = 13", "merge height (18 = root)", "bond"); style(a[2], r"$\Sigma\chi^3$ per k leaf", "R", r"$\Sigma\chi^3$ / leaf")
for q in a: q.legend(frameon=False, fontsize=8, loc="upper left" if q is not a[1] else "upper right")
fig.savefig(D + "/loose-scaling.png", dpi=130)
