"""Largest term of the 50% floor run at each R: rank from y, Fx and the analytic
G at the floor allowance b_A 2^(-bits(B)/2), b_A = max(lambda b_now, phi E sqrt(vol A)),
and at the full forward-error estimate (phi = 1).  usage: floor_terms.py R"""
import json, sys, numpy as np, scipy.fft as sf
R = int(sys.argv[1]); N = 1 << R; e = np.sqrt(2 * R - 1)
T, D, J = {11: (.0125, "../noise/R11", "floor-R11.json"), 12: (.00625, "runs/main", "main.json"), 13: (.003125, "../noise/R13", "floor-R13.json")}[R]
r = next(t for t in json.load(open(J))["inverse"] if t["rule"] == "oracle-floor:0.5"); b = r["node_budget"]; p = r["retained_peak"]
t = json.load(open(D + "/inverse0.tree.json")); m = np.fromfile(D + "/inverse0.terms.f64", "<f8").reshape(-1, 7)[::97]; n = t["nodes"][p["r_node"]]; A, B = n["box"], t["k_leaves"][p["k_leaf"]]
vol = lambda q: .5 ** (q[0][0] + q[1][0]); w = [q["weight"] ** .5 for q in t["nodes"]]
c0 = np.mean([v[6] / w[int(v[1])] / vol(t["k_leaves"][int(v[0])]) ** .5 for v in m])
floor = b["input_error"] * vol(A) ** .5; now = c0 * n["weight"] ** .5; bA = max(b["lambda"] * now, b["phi"] * floor)
S = sum(max(b["lambda"] * c0 * v, b["phi"] * b["input_error"] * vol(q["box"]) ** .5) ** 2 for v, q in zip(w, t["nodes"])); print("R", R, "budget check", S / sum((c0 * v) ** 2 for v in w))
s = tuple(slice(v * (N >> q), (v + 1) * (N >> q)) for q, v in A); rd = lambda f: np.memmap(f"{D}/{f}", "<c16", "r", shape=(N, N)); c = np.cos(2 * np.pi * np.arange(N) / N)
F = {"y": np.array(rd("y.c128")[s])}; F["Fx"] = sf.fft2(np.array(rd("x.c128")), norm="ortho", overwrite_x=True)[s].copy(); F["G"] = sf.fft2(1 / (2 * (c[:, None] + c[None]) + 1 + 1j * np.pi * T), norm="ortho", overwrite_x=True)[s].copy()
W = [np.exp(2j * np.pi * ((np.arange(v * (N >> q), (v + 1) * (N >> q))[:, None] * np.arange(u * (N >> h), (u + 1) * (N >> h))[None]) % N) / N) for (q, v), (h, u) in zip(B, A)]
o = [2 * l for l in range(B[0][0], R)] + [2 * l + 1 for l in range(B[1][0], R)]; out = {}
for k, f in F.items():
    v = (W[0] @ f @ W[1].T / N).reshape((2,) * len(o)).transpose(np.argsort(o)); q = [np.sqrt(np.append(np.cumsum(np.linalg.svd(v.reshape(1 << i, -1), compute_uv=False)[::-1] ** 2)[::-1], 0)) for i in range(2, len(o) - 1)]
    out[k] = [max(int(np.argmax(d <= a * vol(B) ** .5 / e)) for d in q) for a in (now, bA, floor)]
res = dict(R=R, A=A, B=B, bond=p["bond"], height=p["height"], on_floor=bool(bA > b["lambda"] * now), gain=bA / now, forward_error=float(np.linalg.norm(F["y"] - F["Fx"])) / bA, ranks=out); print(res); json.dump(res, open(f"floor-term-{R}.json", "w"))
