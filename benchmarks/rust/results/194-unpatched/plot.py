"""Method C against the unpatched SRC round trip, s1, 8 threads (tensor4all-meta#194)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); T1, T2, G = "#191919", "#666666", "#e6e6e6"; d = json.load(open(D + "/comparison.json")); R = [11, 12, 13]
fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), layout="constrained")
for a, (k, t) in zip(ax, (("forward_seconds", "Forward: time (s)"), ("inverse_seconds", "Inverse: time (s)"), ("y_params", "Stored G(r): parameters"), ("y_bond", "Stored G(r): largest bond"))):
    for m, c, l in (("unpatched", "#2a78d6", "unpatched"), ("method_c", "#eda100", "Method C")):
        v = [d[m][str(r)][k] for r in R]; a.semilogy(R, v, color=c, lw=2, marker="o", ms=7, label=l)
        for r, q in zip(R, v): a.annotate(f"{q/1e6:.2f} M" if q > 5e4 else f"{q:.0f}" if q >= 10 else f"{q:.1f}", (r, q), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=T1)
    lo, hi = a.get_ylim(); a.set_ylim(lo * .8, hi * 1.6); a.set_xlim(10.75, 13.25); a.set_xticks(R); a.set_xlabel("R (T halves per step)", color=T2, fontsize=9); a.set_title(t, fontsize=10, color=T1, loc="left"); a.grid(color=G, lw=.8); a.set_axisbelow(True); a.tick_params(colors=T2, labelsize=8)
    for s in ("top", "right"): a.spines[s].set_visible(False)
ax[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.savefig(D + "/unpatched-vs-method-c.png", dpi=120)
