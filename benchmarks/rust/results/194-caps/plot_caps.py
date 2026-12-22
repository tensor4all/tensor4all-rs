"""Growth with falling T: constant and sqrt(beta) caps, and the unpatched route, s1 (tensor4all-meta#194)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); T1, T2, G = "#191919", "#666666", "#e6e6e6"; d = json.load(open(D + "/caps.json")); R = [11, 12, 13]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
def style(a, t, y):
    a.set_title(t, fontsize=10, color=T1, loc="left"); a.set_ylabel(y, color=T2, fontsize=9); a.set_xlabel("R (T halves per step)", color=T2, fontsize=9); a.set_xticks(R); a.set_xlim(10.8, 13.45); a.grid(color=G, lw=.8); a.set_axisbelow(True); a.tick_params(colors=T2, labelsize=8); a.legend(frameon=False, fontsize=8, loc="upper left", handlelength=4)
    for s in ("top", "right"): a.spines[s].set_visible(False)
S = {"32": ("#2a78d6", "-", "cap 32"), "64": ("#eda100", "-", "cap 64"), "64-91-128": ("#4a3aa7", "--", "cap 64, 91, 128"), "155": ("#1baf7a", "-", "cap 155")}
for a, w, names in ((ax[0], "forward", ("32", "64", "64-91-128")), (ax[1], "inverse", ("64", "64-91-128", "155"))):
    for n in names:
        c, ls, l = S[n]; v = [q["merge_cpu"] for q in d[w][n]]; a.semilogy(R, v, color=c, ls=ls, lw=2, marker="o", ms=6, label=f"{l}: ×{v[1]/v[0]:.1f}, ×{v[2]/v[1]:.1f}")
    u = [d["unpatched"][str(r)]["1"][w]["seconds"] for r in R]; a.semilogy(R, u, color=T2, lw=2, marker="s", ms=5, label=f"unpatched, whole transform: ×{u[1]/u[0]:.1f}, ×{u[2]/u[1]:.1f}")
    a.set_ylim(3, 6000 if w == "forward" else 2500); style(a, f"{w.capitalize()}: CPU time of the merges", "CPU seconds")
for n in ("32", "64"):
    c, ls, l = S[n]; ax[2].plot(R, [q["chi3"] / k / q["heights"] for q, k in zip(d["forward"][n], d["k_patches"])], color=c, lw=2, marker="o", ms=6, label=l)
ax[2].set_ylim(0, 7000); style(ax[2], r"Forward: $\Sigma\chi^3$ per k patch and merge height", r"$\Sigma\chi^3$ / (patches × heights)")
fig.savefig(D + "/caps.png", dpi=120)
