"""Full-resolution look at the error of the peak box and of the round trip, R = 12."""
import numpy as np, scipy.fft as sf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
N, T, B = 4096, 0.00625, "../budget/runs/main/"
rd = lambda f: np.memmap(B + f, "<c16", "r", shape=(N, N)); c = np.cos(2 * np.pi * np.arange(N) / N)
exact = 1 / (2 * (c[:, None] + c[None]) + 1 + 1j * np.pi * T); s = (slice(512, 1024), slice(None))
def part(f):
    w = np.zeros((N, N), complex); w[s] = f[s]; return sf.ifft2(w, norm="ortho", overwrite_x=True)
F = sf.fft2(exact, norm="ortho"); g = part(F); d = part(rd("y.c128")) - g; dr = np.array(rd("y.c128")[s]) - F[s]; Fr = F[s].copy(); del F
# is the error a set of copies of the signal shifted by fractions of the zone?
G2 = np.abs(g) ** 2; E2 = np.abs(d) ** 2; fg, fe = sf.rfft2(G2 - G2.mean()), sf.rfft2(E2 - E2.mean())
cor = sf.irfft2(np.conj(fg) * fe, s=(N, N)); cor /= np.sqrt((abs(G2 - G2.mean()) ** 2).sum() * (abs(E2 - E2.mean()) ** 2).sum())
print("correlation of |error|^2 with |signal|^2 shifted by (i, j) quarter zones"); print(np.round(cor[::N // 4, ::N // 4], 3))
print("top shifts/N:", [(round(i / N, 4), round(j / N, 4), round(float(cor[i, j]), 3)) for i, j in (np.unravel_index(q, cor.shape) for q in np.argsort(-cor[::16, ::16], axis=None)[:0])])
near = G2 > 1e-3 * G2.max(); print("share of the error norm^2 where the signal is weak: %.2f, area %.2f" % (E2[~near].sum() / E2.sum(), (~near).mean()))
fl = np.zeros(N, bool)
print("error by r row block of 64 columns (norm):"); e = np.linalg.norm(dr.reshape(512, 64, 64), axis=(0, 2)); print(np.array2string(e, precision=1, max_line_width=150)); print("jump |y - exact| zeroed share:", float((np.array(rd("y.c128")[s]) == 0).mean()), "norm of the dropped part", float(np.linalg.norm(Fr[np.array(rd("y.c128")[s]) == 0])), "total error", float(np.linalg.norm(dr)))
z = rd("inverse0.z.c128"); fig, a = plt.subplots(2, 3, figsize=(18, 12), layout="constrained")
b = 4; m = np.abs(d).reshape(1024, b, 1024, b).max(axis=(1, 3)).T
a[0, 0].imshow(m, origin="lower", cmap="magma", norm=LogNorm(1e-6, 2e-3)); a[0, 0].set_title("peak box: |error|, whole zone, log scale")
a[0, 1].imshow(np.abs(g).reshape(1024, b, 1024, b).max(axis=(1, 3)).T, origin="lower", cmap="magma", norm=LogNorm(1e-6, .35)); a[0, 1].set_title("peak box: |signal|, log scale")
w = (slice(3180, 3692), slice(1792, 2304)); im = a[0, 2].imshow(np.abs(d[w]).T, origin="lower", cmap="magma", norm=LogNorm(1e-6, 2e-3), interpolation="nearest"); a[0, 2].set_title("peak box: |error|, 512 x 512 points at the arc tip"); fig.colorbar(im, ax=a[0, 2])
im = a[1, 0].imshow(np.abs(dr).T, origin="lower", aspect="auto", cmap="magma", norm=LogNorm(1e-7, 1e-2), interpolation="nearest"); a[1, 0].set_title("r box: |y - exact|"); fig.colorbar(im, ax=a[1, 0])
a[1, 1].imshow(np.abs(Fr).T, origin="lower", aspect="auto", cmap="magma", norm=LogNorm(1e-7, 1e-1), interpolation="nearest"); a[1, 1].set_title("r box: |exact G(r)|")
q = np.abs(z - exact); im = a[1, 2].imshow(q.reshape(1024, b, 1024, b).max(axis=(1, 3)).T, origin="lower", cmap="magma", norm=LogNorm(1e-5, 2.5e-3)); a[1, 2].set_title("round trip: |error|, whole zone, log scale"); fig.colorbar(im, ax=a[1, 2])
for x in a.flat: x.set_xticks([]); x.set_yticks([])
fig.savefig("R12-zoom.png", dpi=100)
