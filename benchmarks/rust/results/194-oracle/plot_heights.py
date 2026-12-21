"""Max retained bond by merge height, R = 12 inverse (tensor4all-meta#194, experiment 1)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

def series(path):
    d = json.load(open(os.path.join(D, path)))
    out = {}
    for t in d["inverse"]:
        out[t["work_rule"]] = [r["max_bond"] for r in t["rounds"]]
    return d, out

panels = [("or-s1-R12-fwd32.json", "83 r patches\n(forward cap 32)"),
          ("or-s1-R12-fwdgrown.json", "4 r patches\n(forward uncapped), control")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True,
                         gridspec_kw={"width_ratios": [17, 5]})
for ax, (path, title) in zip(axes, panels):
    d, s = series(path)
    for rule, color, label in [("grown", ORANGE, "adaptive, uncapped"),
                               ("oracle", BLUE, "fixed original k leaves")]:
        y = s[rule]
        ax.plot(range(len(y)), y, color=color, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
        peak = max(range(len(y)), key=lambda h: y[h])
        ax.annotate(f"{y[peak]}", (peak, y[peak]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9, color=TEXT)
    ax.axhline(8, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("merge height" if ax is axes[1] else "merge height (0 = Level 0, last = root)", fontsize=9, color=TEXT2)
    ax.set_xticks(range(len(s["oracle"])))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
axes[0].set_ylabel("max retained bond", fontsize=9, color=TEXT2)
axes[0].text(-0.3, 12, "input bond χp = 8", va="bottom", ha="left", fontsize=8, color=TEXT2)
axes[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.suptitle("s1, R = 12, T = 0.00625: inverse r → k, max retained bond by height",
             fontsize=11, color=TEXT, x=0.01, ha="left")
fig.tight_layout()
out = os.path.join(D, "oracle-R12-bond-by-height.png")
fig.savefig(out, dpi=150)
print(out)
