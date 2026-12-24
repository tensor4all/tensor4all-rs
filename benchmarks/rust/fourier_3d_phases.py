"""Time, share and rate of every phase: fourier_3d_phases.py [-s] FILE.json...   -s: one row per site."""
import collections, json, sys
KIND = ["product", "qr", "svd", "solve"]
KEY = {"prefix": "a1 prefix", "sketch": "a2 sketch", "projection": "b projection", "qr factor": "c pivoted QR", "qr project": "d projection on old columns",
       "qr rebuild": "d Q R of the old columns", "qr right": "d Q^H A", "estimate": "e estimate", "qr": "f copies in QR"}
def new(m, old, add, rank):
    """Real operations of complex QR of the new columns, and of two projections on the old ones."""
    k = add; return 4 * (4 * m * k * k - 4 * k**3 / 3), 4 * 8 * m * old * add
def show(title, rows, total):
    print(f"\n{title}\n{'phase':34}{'s':>9}{'%':>6}{'kernel s':>10}{'other s':>9}{'Gflop':>11}{'Gflop/s':>9}")
    for name, (sec, ker) in sorted(rows.items(), key=lambda x: -x[1][0]):
        ks, ops = sum(k[0] for k in ker), sum(k[1] for k in ker)
        print(f"{KEY.get(name, name or 'outside'):34}{sec:9.2f}{100*sec/total:6.1f}{ks:10.2f}{sec-ks:9.2f}{ops/1e9:11.1f}{ops/1e9/ks if ks else 0:9.1f}")
def add(rows, name, sec, ker):
    s, k = rows.setdefault(name, [0.0, [[0.0]*3 for _ in KIND]]); rows[name][0] = s + sec
    for a, b in zip(k, ker):
        for i in range(3): a[i] += b[i]
if __name__ == "__main__":
    sites = "-s" in sys.argv
    for f in [a for a in sys.argv[1:] if a != "-s"]:
        d = json.load(open(f)); rows = {}; per = collections.OrderedDict(); once = [0.0, 0.0]; grow = calls = 0
        for t in d["transforms"]:
            for p in t["phases"]:
                src = p["label"].startswith("src")
                for name, (sec, ker) in p["phases"].items():
                    n = name if src else ("sweep" if p["label"].startswith("sweep") else "norm check, end")
                    if src and name == "": n = "outside"
                    add(rows, n, sec, ker)
                    if src: add(per.setdefault((t["axis"], p["label"]), {}), n, sec, ker)
                for s in p["sketches"]:
                    calls += 1; grow += s[1] > 0; q, o = new(*s); once[0] += q; once[1] += o
        total = sum(r[0] for r in rows.values())
        show(f"## {f}: x + y + z {total:.1f} s", rows, total)
        print(f"sketch factorizations {calls}, of them extensions {grow}; if only new columns were factored: QR {once[0]/1e9:.1f} Gflop, projections {once[1]/1e9:.1f} Gflop")
        if sites:
            for t in d["transforms"]:
                print(f"\n### {f} {t['axis']}: site | rows x rank | factorizations | " + " | ".join(KEY.values()))
                for p in t["phases"]:
                    if not p["label"].startswith("src") or not p["sketches"]: continue
                    r = per[(t["axis"], p["label"])]; m, _, _, k = p["sketches"][-1]
                    cell = lambda n: "-" if n not in r else "%.2f s, %.0f" % (r[n][0], sum(x[1] for x in r[n][1]) / 1e9 / max(sum(x[0] for x in r[n][1]), 1e-12))
                    print(f"{p['label'][4:]} | {m} x {k} | {len(p['sketches'])} | " + " | ".join(cell(n) for n in KEY))
