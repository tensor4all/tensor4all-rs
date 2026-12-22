"""Rank of P_B F^-1 P_A (F G), analytic G only, for the same (A, B) at every R.
A and B are fractions of the zone, and N T is constant, so this is one fixed
region in units of the thermal length. The allowance follows the rule of the
runs: c_R |F_A| 2^(-bits(B)/2), with c_R read from each saved tree."""
import json, numpy as np, scipy.fft as sf
from multiprocessing import get_context
cases = {"peak": ([[3, 1], [0, 0]], [[2, 3], [2, 0]]), "child": ([[3, 1], [2, 0]], [[2, 3], [2, 3]]), "R13 height 4": ([[3, 6], [3, 1]], [[2, 0], [2, 3]]), "R13 height 3": ([[4, 13], [3, 1]], [[2, 0], [2, 3]])}
runs = {10: (0.025, "../budget/check"), 11: (0.0125, "R11"), 12: (0.00625, "../budget/runs/main"), 13: (0.003125, "R13")}
def tail(z): return np.sqrt(np.append(np.cumsum(z[::-1] ** 2)[::-1], 0))
def one(a):
    R, name, f, A, B, scale = a; N = 1 << R; e = np.sqrt(2 * R - 1)
    W = [np.exp(2j * np.pi * ((np.arange(v * (N >> q), (v + 1) * (N >> q))[:, None] * np.arange(w * (N >> p), (w + 1) * (N >> p))[None]) % N) / N) for (q, v), (p, w) in zip(B, A)]
    t = W[0] @ f @ W[1].T / N; allow = scale * np.linalg.norm(f) * .5 ** ((B[0][0] + B[1][0]) / 2)
    o = [2 * l for l in range(B[0][0], R)] + [2 * l + 1 for l in range(B[1][0], R)]; q = t.reshape((2,) * len(o)).transpose(np.argsort(o))
    r = [int(np.argmax(tail(np.linalg.svd(q.reshape(1 << i, -1), compute_uv=False)) <= allow / e)) for i in range(2, len(o) - 1)]
    return name, R, max(r), float(allow), float(np.linalg.norm(t))
jobs = []
for R, (T, D) in runs.items():
    t = json.load(open(D + "/inverse0.tree.json")); m = np.fromfile(D + "/inverse0.terms.f64", "<f8").reshape(-1, 7)[::97]
    w = np.array([n["weight"] ** .5 for n in t["nodes"]]); vol = np.array([.5 ** ((b[0][0] + b[1][0]) / 2) for b in t["k_leaves"]])
    s = m[:, 6] / w[m[:, 1].astype(int)] / vol[m[:, 0].astype(int)]; assert np.ptp(s) < 1e-9 * s.mean(), "the allowance rule differs"
    N = 1 << R; c = np.cos(2 * np.pi * np.arange(N) / N); F = sf.fft2(1 / (2 * (c[:, None] + c[None]) + 1 + 1j * np.pi * T), norm="ortho", overwrite_x=True)
    print(R, "c_R %.3e" % s.mean(), flush=True)
    for name, (A, B) in cases.items(): jobs.append((R, name, F[tuple(slice(v * (N >> q), (v + 1) * (N >> q)) for q, v in A)].copy(), A, B, float(s.mean())))
    del F
with get_context("fork").Pool(3) as pool: res = pool.map(one, jobs, chunksize=1)
for name in cases: print(name, cases[name], [(R, r, "%.1e" % (a / t)) for n, R, r, a, t in res if n == name])
json.dump([dict(zip(("case", "R", "rank", "allowance", "term_norm"), r)) for r in res], open("fixed.json", "w"))
