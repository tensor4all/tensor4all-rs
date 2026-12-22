"""Peak term (usage: split.py R T DIR): which part of the forward error raises the rank?"""
import json, sys, numpy as np, scipy.fft as sf
R, T, D = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3] + "/"; N = 1 << R; e = np.sqrt(2 * R - 1)
rd = lambda f: np.memmap(D + f, "<c16", "r", shape=(N, N)); c = np.cos(2 * np.pi * np.arange(N) / N)
p = next(t for t in json.load(open(f"R{R}-terms.json"))["terms"] if t["peak"]); b = p["k_box"]; allow = p["allowance"]
A = [np.arange(v * (N >> q), (v + 1) * (N >> q)) for q, v in p["r_box"]]; s = tuple(slice(a[0], a[-1] + 1) for a in A); g = sf.fft2(1 / (2 * (c[:, None] + c[None]) + 1 + 1j * np.pi * T), norm="ortho", overwrite_x=True)[s].copy(); y = np.array(rd("y.c128")[s]); keep = y != 0
k = [np.arange(v * (N >> q), (v + 1) * (N >> q)) for q, v in b]
W = [np.exp(2j * np.pi * ((k[0][:, None] * A[0]) % N) / N), np.exp(2j * np.pi * ((k[1][:, None] * A[1]) % N) / N)]
def rank(f, a=allow):
    v = W[0] @ f @ W[1].T / N; o = [2 * l for l in range(b[0][0], R)] + [2 * l + 1 for l in range(b[1][0], R)]
    q = v.reshape((2,) * len(o)).transpose(np.argsort(o)); out = 0
    for i in range(5, len(o) - 4):
        z = np.linalg.svd(q.reshape(1 << i, -1), compute_uv=False); out = max(out, int(np.argmax(np.sqrt(np.append(np.cumsum(z[::-1] ** 2)[::-1], 0)) <= a / e)))
    return out, float(np.linalg.norm(v))
print("allowance", allow)
for n, f in (("exact", g), ("exact, dropped half set to 0", g * keep), ("exact + noise on the kept half", g * ~keep + y), ("computed y", y), ("noise alone (kept half)", y - g * keep), ("dropped part alone", g * ~keep)): print(n, rank(f), "r norm %.3f" % np.linalg.norm(f), flush=True)
