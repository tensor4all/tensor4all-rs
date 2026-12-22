"""tensor4all-meta#194: rank of P_B F^-1 P_A applied to y, Fx and the exact
transform of the analytic G, for the terms with the largest bonds.
usage: terms.py DIR R T OUT.json   (DIR: x.c128, y.c128, inverse0.*)

Site 2l + a carries bit l of axis a, most significant first. The rounding of a
term with allowance d keeps, per cut, a tail of at most d / sqrt(2R - 1).
"""
import json, sys
from multiprocessing import get_context
import numpy as np, scipy.fft as sf
D, R, T, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
N = 1 << R; e = np.sqrt(2 * R - 1)
rd = lambda f: np.memmap(f"{D}/{f}", "<c16", "r", shape=(N, N))
c = np.cos(2 * np.pi * np.arange(N) / N)
def green(i, j): return 1 / (2 * (c[i][:, None] + c[j][None, :]) + 1 + 1j * np.pi * T)
all_ = np.arange(N)
rng = lambda b: [(v * (N >> q), (v + 1) * (N >> q)) for q, v in b]
sl = lambda b: tuple(slice(*p) for p in rng(b))
t = json.load(open(f"{D}/inverse0.tree.json")); nodes, leaves = t["nodes"], t["k_leaves"]
m = np.fromfile(f"{D}/inverse0.terms.f64", "<f8").reshape(-1, 7)
top = m[np.argmax(m[:, 4])]; peak_h = int(top[2])
pick = []
for h in range(3, peak_h + 1):
    s = m[m[:, 2] == h]; pick += list(s[np.argsort(-s[:, 4], kind="stable")][:2])
# The r box and k leaf of the R = 11 and 12 peaks, also where the peak has moved.
fixed = [[3, 1], [0, 0]], [[2, 3], [2, 0]]
index = [i for i, n in enumerate(nodes) if n["box"] == fixed[0]]
if index and fixed[1] in leaves:
    same = m[(m[:, 0] == leaves.index(fixed[1])) & (m[:, 1] == index[0])]
    pick += [p for p in same if not any(p[0] == q[0] and p[1] == q[1] for q in pick)]
used = sorted({int(p[1]) for p in pick})

x, y = rd("x.c128"), rd("y.c128")
g = green(all_, all_); nx, ng = float(np.linalg.norm(x)), float(np.linalg.norm(g))
s = float(np.vdot(g, x).real / ng**2)                       # scale of the stored input, 1 if none
input_error = float(np.linalg.norm(x - s * g) / (s * ng))
g = sf.fft2(g, norm="ortho", overwrite_x=True) * s
F = {"G": {i: g[sl(nodes[i]["box"])].copy() for i in used}}; del g
fx = sf.fft2(np.array(x), norm="ortho", overwrite_x=True)
forward_error = float(np.linalg.norm(y - fx) / nx)
F["Fx"] = {i: fx[sl(nodes[i]["box"])].copy() for i in used}; del fx
F["y"] = {i: np.array(y[sl(nodes[i]["box"])]) for i in used}
res = {"R": R, "T": T, "norm_x": nx, "scale": s, "input_error": input_error, "forward_error": forward_error, "terms": []}
print("scale %.12f input error %.2e forward error %.2e" % (s, input_error, forward_error))

def back(f, a, b):
    """The exact term: P_B F^-1 of f on the r box a."""
    W = [np.exp(2j * np.pi * ((np.arange(*k)[:, None] * np.arange(*r)[None, :]) % N) / N) for k, r in zip(rng(b), rng(a))]
    return W[0] @ f @ W[1].T / N
def spectra(block, b):
    o = [2 * l for l in range(b[0][0], R)] + [2 * l + 1 for l in range(b[1][0], R)]
    q = block.reshape((2,) * len(o)).transpose(np.argsort(o))
    return [np.linalg.svd(q.reshape(1 << i, -1), compute_uv=False) for i in range(1, len(o))]
tail = lambda v: np.sqrt(np.append(np.cumsum(v[::-1] ** 2)[::-1], 0))
rank = lambda S, d: max(int(np.argmax(tail(v) <= d / e)) for v in S)
nrm = lambda v: float(np.linalg.norm(v))
def one(p):
    j, i, h, bond, allow = int(p[0]), int(p[1]), int(p[2]), int(p[4]), float(p[6])
    a, b = nodes[i]["box"], leaves[j]; v = {k: back(F[k][i], a, b) for k in F}
    S = {k: spectra(v[k], b) for k in v}
    cut = {k: int(np.argmax([np.argmax(tail(q) <= allow / e) for q in S[k]])) for k in S}
    row = {"height": h, "node": i, "leaf": j, "r_box": a, "k_box": b, "fixed": a == fixed[0] and b == fixed[1], "bond": bond, "allowance": allow, "peak": bool(bond == top[4] and h == peak_h and j == top[0] and i == top[1]),
           "rank": {k: rank(S[k], allow) for k in S}, "rank_at": {str(f): {k: rank(S[k], f * allow) for k in S} for f in (.1, 10, 100)},
           "box_norm": {k: nrm(F[k][i]) / nx for k in F}, "term_norm": {k: nrm(v[k]) for k in v},
           "box_forward_error": nrm(F["y"][i] - F["Fx"][i]) / nx, "box_input_error": nrm(F["Fx"][i] - F["G"][i]) / nx,
           "term_forward_error": nrm(v["y"] - v["Fx"]), "term_input_error": nrm(v["Fx"] - v["G"]),
           "sigma": {k: S[k][cut["y"]].tolist() for k in S}}
    if row["peak"]:
        w = rd("inverse0.peak.c128")[sl(b)]; row["check_term_vs_run"] = nrm(w - v["y"]) / allow
    return row
with get_context('fork').Pool(4) as pool:
    rows = pool.map(one, pick, chunksize=1)
for row in rows:
    res["terms"].append(row)
    h, i, j, a, b, bond, allow = (row[k] for k in ('height', 'node', 'leaf', 'r_box', 'k_box', 'bond', 'allowance'))
    print(h, "node", i, "leaf", j, "A", a, "B", b, "bond", bond, "rank", row["rank"], "x10", row["rank_at"]["10"], "| allow %.1e norm %.1e fwd err %.1e input err %.1e" % (allow, row["term_norm"]["G"], row["term_forward_error"], row["term_input_error"]), row.get("check_term_vs_run", ""), flush=True)
json.dump(res, open(out, "w"))
