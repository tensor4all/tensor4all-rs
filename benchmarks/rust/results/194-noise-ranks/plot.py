"""Ranks of the largest oracle terms from y, Fx and the analytic G (tensor4all-meta#194)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); T, T2, G = "#191919", "#666666", "#e6e6e6"
C = {"y": ("#2a78d6", "computed y"), "Fx": ("#eb6834", "exact transform of the compressed input"), "G": ("#1baf7a", "exact transform of the analytic G")}
def style(ax, t, x, y):
    ax.set_title(t, fontsize=10, color=T, loc="left"); ax.set_xlabel(x, color=T2, fontsize=9); ax.set_ylabel(y, color=T2, fontsize=9)
    ax.grid(color=G, lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=T2, labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
d = {r: json.load(open(f"{D}/R{r}-terms.json")) for r in (11, 12, 13)}
peak = {r: next(t for t in v["terms"] if t["peak"]) for r, v in d.items()}
fig, a = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
for k, (c, l) in C.items():
    v = [peak[r]["rank"][k] for r in d]
    a[0].plot(list(d), v, color=c, lw=2, marker="o", ms=6, label=l)
    for r, q in zip(d, v): a[0].annotate(q, (r, q), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=T2)
    for r, m in zip(d, "osD"):
        h = sorted({t["height"] for t in d[r]["terms"]})
        a[1].plot(h, [max(t["rank"][k] for t in d[r]["terms"] if t["height"] == q) for q in h], color=c, lw=1.5, marker=m, ms=5, label=f"R = {r}" if k == "y" else None)
    s = peak[13]["sigma"][k]; a[2].semilogy(range(1, len(s) + 1), s, color=c, lw=2, label=l)
a[2].axhline(peak[13]["allowance"] / 25 ** .5, color=T2, lw=1, ls="--"); a[2].text(.98, peak[13]["allowance"] / 25 ** .5 * 1.3, "allowance per cut", transform=a[2].get_yaxis_transform(), ha="right", fontsize=8, color=T2)
a[0].set_xticks(list(d), [f"{r}\nT = {v['T']}" for r, v in d.items()]); a[0].set_yscale("log", base=2); a[0].set_yticks([8, 16, 32, 64, 128, 256, 512], [8, 16, 32, 64, 128, 256, 512]); a[1].set_yscale("log", base=2); a[1].set_yticks([8, 16, 32, 64, 128, 256, 512], [8, 16, 32, 64, 128, 256, 512])
style(a[0], "Rank of the peak term, same allowance", "R", "rank"); style(a[1], "Largest of the two tested terms per height", "merge height", "rank"); style(a[2], "Singular values of the peak term, R = 13", "index", "singular value")
a[0].legend(frameon=False, fontsize=8); a[1].legend(frameon=False, fontsize=8)
fig.savefig(D + "/noise-ranks.png", dpi=130)
