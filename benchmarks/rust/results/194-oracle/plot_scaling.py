"""Max retained bond by height, R = 10..13 at 2^R T = 25.6, forward cap 32 (tensor4all-meta#194)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__))
COLORS = {10: "#257de0", 11: "#f47230", 12: "#00b894", 13: "#6a4ce2"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
data = {}
for R in COLORS:
    d = json.load(open(os.path.join(D, f"or-s1-R{R}-fwd32.json")))
    data[R] = (d, {t["work_rule"]: [r["max_bond"] for r in t["rounds"]] for t in d["inverse"]})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (rule, title) in zip(axes, [("oracle", "fixed original k leaves (oracle)"),
                                    ("grown", "adaptive, uncapped")]):
    for R, color in COLORS.items():
        d, s = data[R]
        y = s[rule]
        r_patches = d["forward"]["final"]["regions"]
        ax.plot(range(len(y)), y, color=color, lw=2, marker="o", ms=4.5,
                markeredgecolor="white", markeredgewidth=1.2,
                label=f"R = {R}, T = {d['temperature']:g} ({r_patches} r patches)", zorder=3)
        peak = max(range(len(y)), key=lambda h: y[h])
        if R == 10:
            continue
        ax.annotate(f"{y[peak]}", (peak, y[peak]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("merge height (0 = Level 0, last = root)", fontsize=9, color=TEXT2)
    ax.set_xticks(range(0, 19, 2))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
axes[0].set_ylabel("max retained bond", fontsize=9, color=TEXT2)
axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
fig.suptitle("s1, inverse r → k of the forward cap-32 output, 2^R T = 25.6: max retained bond by height",
             fontsize=11, color=TEXT, x=0.01, ha="left")
fig.tight_layout()
out = os.path.join(D, "oracle-scaling-bond-by-height.png")
fig.savefig(out, dpi=150)
print(out)
