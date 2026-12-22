"""Scaling of Method C's own inverse with the budget floor, s1 (tensor4all-meta#194)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); T1, T2, G = "#191919", "#666666", "#e6e6e6"; d = {k: {int(r): v for r, v in x.items()} for k, x in json.load(open(D + "/scaling.json")).items()}
S = {"32+j": ("#2a78d6", "-", "cap 32, current, 1e-4"), "32+j+b0.5@3e-4": ("#eda100", "-", "cap 32, floor, 3e-4"), "grown": ("#2a78d6", "--", "no cap, current, 1e-4"), "grown+b0.5@3e-4": ("#eda100", "--", "no cap, floor, 3e-4")}
def style(ax, t, x, y):
    ax.set_title(t, fontsize=10, color=T1, loc="left"); ax.set_xlabel(x, color=T2, fontsize=9); ax.set_ylabel(y, color=T2, fontsize=9); ax.grid(color=G, lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=T2, labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig, a = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
for k, (c, ls, l) in S.items():
    v = d[k]; x = sorted(v); a[0].semilogy(x, [v[r]["total"] for r in x], color=c, ls=ls, lw=2, marker="o", ms=6, label=l); a[1].semilogy(x, [sum(v[r]["chi3"]) / v[r]["k_patches_in"] for r in x], color=c, ls=ls, lw=2, marker="o", ms=6, label=l)
    a[0].annotate(f"{v[x[-1]]['total']:.0f} s", (x[-1], v[x[-1]]["total"]), textcoords="offset points", xytext=(8, -3), fontsize=8, color=T2)
g = d["grown+b0.5@3e-4"]; a[0].semilogy([11, 12, 13], [9 * g[r]["k_patches_in"] / g[11]["k_patches_in"] for r in (11, 12, 13)], color=T2, ls=":", lw=1.4, label="proportional to the k patches")
f = d["32+j+b0.5@3e-4"]; w = .36
for i, (n, b) in enumerate((("height 0 (splitting and joining the Level 0 images)", 0), ("all later merges", 1))):
    a[2].bar([q + (i - .5) * w for q in range(3)], [f[r]["seconds"][0] if b == 0 else sum(f[r]["seconds"][1:]) for r in (11, 12, 13)], w * .94, color=["#eda100", "#4a3aa7"][i], label=n)
    for q, r in enumerate((11, 12, 13)):
        v = f[r]["seconds"][0] if b == 0 else sum(f[r]["seconds"][1:]); a[2].annotate(f"{v:.0f}", (q + (i - .5) * w, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, color=T1)
a[2].set_xticks(range(3), [11, 12, 13]); a[0].set_xticks([11, 12, 13]); a[1].set_xticks([11, 12, 13]); a[0].set_xlim(10.9, 13.35)
style(a[0], "Whole inverse (T halves per step)", "R", "seconds"); style(a[1], r"Merge work $\Sigma\chi^3$ per input k patch", "R", r"$\Sigma\chi^3$ / patch"); style(a[2], "Cap 32, floor, 3e-4: where the merge time goes", "R", "seconds")
for q in a: q.legend(frameon=False, fontsize=8, loc="upper left", handlelength=4.5)
a[2].set_ylim(0, 95); a[0].set_ylim(6, 6000); a[1].set_ylim(1e4, 1.5e7); fig.savefig(D + "/own-floor-scaling.png", dpi=130)
