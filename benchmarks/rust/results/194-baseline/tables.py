"""Write tables.md: time per site of every transform and the bond at every cut."""
import collections, glob, json
out = ["# Baseline of tensor4all-meta#194: per-site times and bonds", "",
       "Fixed-length SRC probes. Sites interleave x, y, z from the most significant bit (site 0) on. The first bond is between sites 0 and 1.",
       "Times in seconds: matrix products / QR / SVD / rest, SRC and SVD sweep together.", ""]
for f in sorted(glob.glob("q?-R*-t?.json")):
    d = json.load(open(f)); out += [f"## {f[:-5]}", ""]
    if d["threads"] == 8:
        out += ["Bonds, left to right:", ""]
        out += [f"- {n}: {', '.join(map(str, b))}" for n, b in
                [("combined", d["combine"]["bonds"])] + [("after " + t["axis"], t["bonds"]) for t in d["transforms"]]]
        out += [""]
    per = []
    for t in d["transforms"]:
        c = collections.defaultdict(lambda: [0.0] * 4)
        for label, wall, mat, qr, svd in t["marks"]:
            words = label.replace("[", "").replace(",", "").split()
            site = words[1] if words[0] in ("src", "sweep") else "other"  # sweep: left site of the pair
            v = c[site]
            v[0] += mat; v[1] += qr; v[2] += svd; v[3] += wall - mat - qr - svd
        per.append(c)
    out += ["| site | x | y | z |", "|---:|---|---|---|"]
    for site in sorted(set().union(*per), key=lambda s: int(s) if s != "other" else 99):
        out.append(f"| {site} | " + " | ".join(" / ".join("%.2f" % x for x in c[site]) for c in per) + " |")
    out.append("")
open("tables.md", "w").write("\n".join(out))
