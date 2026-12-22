"""The gw-rs slice layout (g0/analysis/plot_slice_compare.py) for the round trip:
the whole (kx, ky) plane at n = 0, row 1 |value| on one viridis scale, row 2
|value - exact| on one magma scale, both linear. Each pixel is the maximum of a
block of grid points.
usage: gwrs_slices.py R T TERMS.json OUT_PREFIX X.c128 Y.c128 LABEL=Z.c128 ..."""
import json, sys
import numpy as np, scipy.fft as sf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, T, terms, out, xf, yf = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
N = 1 << R; rd = lambda f: np.memmap(f, "<c16", "r", shape=(N, N)); b = N // 1024
c = np.cos(2 * np.pi * np.arange(N) / N)
exact = 1 / (2 * (c[:, None] + c[None]) + 1 + 1j * np.pi * T)
def small(v): return np.abs(v).reshape(1024, b, 1024, b).max(axis=(1, 3)).T     # axis 0 becomes ky, as in gw-rs
def draw(cols, title, what, name):
    fig, ax = plt.subplots(2, len(cols), figsize=(4 * len(cols), 8), layout="constrained")
    top = max(m.max() for _, m, _ in cols); worst = max(e.max() for _, _, e in cols if e is not None)
    for j, (label, m, e) in enumerate(cols):
        im = ax[0, j].imshow(m, origin="lower", extent=(0, 2 * np.pi, 0, 2 * np.pi), cmap="viridis", vmin=0, vmax=top, interpolation="nearest"); ax[0, j].set_title(label)
        if e is None: ax[1, j].axis("off"); continue
        er = ax[1, j].imshow(e, origin="lower", extent=(0, 2 * np.pi, 0, 2 * np.pi), cmap="magma", vmin=0, vmax=worst, interpolation="nearest"); ax[1, j].set_title(f"error, max {e.max():.1e}")
    for q in ax.flat: q.set_xticks([]); q.set_yticks([])
    fig.colorbar(im, ax=ax[0, :].tolist(), shrink=.8, label=what); fig.colorbar(er, ax=ax[1, :].tolist(), shrink=.8, label=f"|{what.strip('|')} − exact|")
    fig.suptitle(title); fig.savefig(f"{out}-{name}.png", dpi=130); print(name, [(l.replace(chr(10), ' '), None if e is None else float(e.max())) for l, _, e in cols])
cols = [("exact", small(exact), None)]
for a in ["compressed input=" + xf] + sys.argv[7:]:
    label, f = a.split("=", 1); v = rd(f); cols.append((label.replace("\\n", "\n"), small(v), small(v - exact)))
draw(cols, f"G0 slice comparison: R={R}, T={T}, mu=-1, n=0", "|G0|", "gwrs-G0"); del cols
A = next(t for t in json.load(open(terms))["terms"] if t["peak"])["r_box"]
s = tuple(slice(v * (N >> q), (v + 1) * (N >> q)) for q, v in A)
def part(f):
    w = np.zeros((N, N), complex); w[s] = f[s]; return sf.ifft2(w, norm="ortho", overwrite_x=True)
g = part(sf.fft2(exact, norm="ortho", overwrite_x=True)); cols = [("exact", small(g), None)]
v = part(sf.fft2(np.array(rd(xf)), norm="ortho", overwrite_x=True)); cols.append(("compressed input,\nexact transform", small(v), small(v - g)))
v = part(rd(yf)); cols.append(("computed G(r)", small(v), small(v - g)))
draw(cols, f"Contribution to G0(k) of the r box with the rank peak, A={A}: R={R}, T={T}, n=0", "|part of G0|", "gwrs-peak-box")
