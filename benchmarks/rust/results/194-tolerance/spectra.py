"""Spectra for tensor4all-meta#194 from the driver dumps: usage spectra.py DIR R OUT.json

DIR holds x.c128, y.c128 and inverse0.*, the baseline oracle inverse. Site 2l + a
carries bit l of axis a, most significant first, and cut c separates sites <= c.
"""
import json, sys
import numpy as np
D, R, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
N = 1 << R
rd = lambda f: np.fromfile(f"{D}/{f}", "<c16").reshape(N, N)
sl = lambda b: tuple(slice(v * (N >> q), (v + 1) * (N >> q)) for q, v in b)

def sites(box):
    return [2 * l + a for l in range(R) for a in (0, 1) if l >= box[a][0]]

def ordered(block, box):
    """The block as a tensor over its free sites, in site order."""
    s = [2 * l for l in range(box[0][0], R)] + [2 * l + 1 for l in range(box[1][0], R)]
    return block.reshape((2,) * len(s)).transpose(np.argsort(s))

def sv(block, box, cut):
    rows = sum(s <= cut for s in sites(box))
    return np.linalg.svd(ordered(block, box).reshape(1 << rows, -1), compute_uv=False)

def tail(s):
    """D(q) for q = 0 .. len(s)."""
    return np.sqrt(np.append(np.cumsum(s[::-1] ** 2)[::-1], 0))

at = lambda D_, q: float(D_[min(q, len(D_) - 1)])
rank = lambda D_, tol: int(np.argmax(D_ <= tol))
x, y, z = rd("x.c128"), rd("y.c128"), rd("inverse0.z.c128")
back = np.fft.ifft2(y, norm="ortho")
nx = np.linalg.norm(x)
t = json.load(open(f"{D}/inverse0.tree.json"))
terms = np.fromfile(f"{D}/inverse0.terms.f64", "<f8").reshape(-1, 7)
root_node = next(i for i, n in enumerate(t["nodes"]) if not n["path"])
root_allow = {int(r[0]): r[6] for r in terms if r[1] == root_node}
res = {"norm_x": nx, "root_node": root_node}

def entry(block, box, cut):
    s = sv(block, box, cut)
    d = tail(s)
    return {"sigma": s.tolist(), "local_norm": float(d[0]), "D8": at(d, 8),
            "D8_over_local": at(d, 8) / float(d[0]), "D8_over_x": at(d, 8) / nx}

# 1. The leaf and cut with the largest root bond.
links = [r["links"] for r in t["roots"]]
j = int(np.argmax([max(l) for l in links]))
box, cut = t["roots"][j]["box"], int(np.argmax(links[j]))
job = t["k_leaves"].index(box)
res["root"] = {"k_leaf": job, "box": box, "cut": cut, "bond": max(links[j]), "allowance": root_allow[job],
               **{n: entry(a[sl(box)], box, cut) for n, a in (("x", x), ("exact", back), ("z", z))}}

# 2. The largest retained term, and the same leaf and cut at the root.
p = t["peak"]
node, box = t["nodes"][p["r_node"]], t["k_leaves"][p["k_leaf"]]
cut = int(np.argmax(p["links"]))
w = np.zeros_like(y); w[sl(node["box"])] = y[sl(node["box"])]
part = np.fft.ifft2(w, norm="ortho")[sl(box)]; del w
v = rd("inverse0.peak.c128")[sl(box)]
res["peak"] = {**p, "r_box": node["box"], "k_box": box, "cut": cut, "root_allowance": root_allow[p["k_leaf"]],
               "root_bond_here": next(r["links"][cut] for r in t["roots"] if r["box"] == box),
               "error_vs_exact": float(np.linalg.norm(v - part)),
               **{n: entry(a, box, cut) for n, a in
                  (("exact_term", part), ("term", v), ("root_x", x[sl(box)]),
                   ("root_exact", back[sl(box)]), ("root_z", z[sl(box)]))}}
d = tail(np.array(res["peak"]["exact_term"]["sigma"])); e = np.sqrt(2 * R - 1)
res["peak"]["exact_rank_at"] = {str(f): rank(d, f * p["allowance"] / e) for f in (1, 3, 10, 30, 100)}

# 3. Every root leaf: the worst cut's D(8) and the rank the exact inverse needs.
rows = []
for r in t["roots"]:
    box, a = r["box"], root_allow[t["k_leaves"].index(r["box"])]
    cuts = sites(box)[:-1]
    row = {"box": box, "bond": max(r["links"]), "allowance": a, "norm": float(np.linalg.norm(back[sl(box)]))}
    for name, arr in (("x", x), ("exact", back), ("z", z)):
        ds = [tail(sv(arr[sl(box)], box, c)) for c in cuts]
        row[name + "_D8"] = max(at(q, 8) for q in ds)
        row[name + "_rank"] = max(rank(q, a / e) for q in ds)
    rows.append(row)
res["leaves"] = rows
json.dump(res, open(out, "w"))
q = lambda v: np.round(np.quantile(v, [0, .25, .5, .75, .9, .99, 1]), 6).tolist()
for k in ("root", "peak"):
    print(k, {a: b for a, b in res[k].items() if not isinstance(b, dict) or a == "exact_rank_at"})
    for a, b in res[k].items():
        if isinstance(b, dict) and "sigma" in b:
            print("  ", a, "local", b["local_norm"], "D8", b["D8"], "/local %.2e /x %.2e" % (b["D8_over_local"], b["D8_over_x"]), "sigma", ["%.1e" % s for s in b["sigma"][:24]])
print("root bonds", q([r["bond"] for r in rows]), "hist", dict(zip(*[a.tolist() for a in np.unique([r["bond"] for r in rows], return_counts=True)])))
for n in ("x", "exact", "z"):
    print(n, "D8/allow", q([r[n + "_D8"] / r["allowance"] for r in rows]), "rank", q([r[n + "_rank"] for r in rows]), "total D8/|x| %.2e" % (np.sqrt(sum(r[n + "_D8"] ** 2 for r in rows)) / nx))
