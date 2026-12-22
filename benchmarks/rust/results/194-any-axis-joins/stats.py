"""Partition statistics of round-trip reports: stats.py REPORT.json [REPORT.json ...]"""
import json, sys
from collections import Counter
import numpy as np
for f in sys.argv[1:]:
    d = json.load(open(f)); R = d["bits"]; N = 1 << R; near = d["input"]["fermi"]["near"]
    k = 2 * np.pi * np.arange(N) / N
    strip = np.abs(2 * (np.cos(k)[:, None] + np.cos(k)[None]) + 1) <= near
    for i, t in enumerate([d["input"], *d["inverse"]]):
        rows = t["fermi"]["rows"]; cover = np.zeros((N, N), np.int32); acc = np.zeros((2, 4)); pts = np.zeros(2)
        for dx, vx, dy, vy, b, p, c, l, cl in rows:
            wx, wy = N >> dx, N >> dy; s = np.s_[vx * wx:(vx + 1) * wx, vy * wy:(vy + 1) * wy]
            cover[s] += 1; inn = int(strip[s].sum()); assert inn == cl
            for g, n in ((0, inn), (1, wx * wy - inn)):
                pts[g] += n; acc[g] += n * np.array([dx, dy, b, p / (wx * wy)])
        name = "input" if i == 0 else t["work_rule"]
        print(f"== {f} {name}: boxes {len(rows)} in strip {sum(r[8] > 0 for r in rows)} away {sum(r[8] == 0 for r in rows)} covers<=1 {cover.max() <= 1} uncovered {int((cover == 0).sum())}")
        print("   dx-dy hist", dict(sorted(Counter(r[0] - r[2] for r in rows).items())), "depth", dict(sorted(Counter(r[0] + r[2] for r in rows).items())))
        print("   dx dy bond params/pt | in", (acc[0] / pts[0]).round(3), "out", (acc[1] / pts[1]).round(3))
        if i:
            j = t["local_joins"]; r = t["rounds"]
            print("   max bond", t["final"]["max_bond"], "params", t["final"]["params"], "peak live boxes", max(x["live_boxes"] for x in r), "params %.4g" % t["peak_live_params"], "chi3 %.4g" % t["bond_cube_sum"], "kept", t["kept_peak"])
            print("   joins tried", j["tries"], "accepted", j["accepted"], j.get("accepted_by_axis"), "resplit", j["resplit"], "/", j["joined_before"], "| L0 %.1f merge %.1f check %.1f s, rss %.2f" % (t["level0_seconds"], t["merge_seconds"], t["measure_seconds"], t["peak_rss_gib"]))
            print("   err inv %.6e rt %.6e bound/tol %.2f" % (t["error_vs_inverse_dft"], t["roundtrip_error_vs_input"], t["error_bound"] / t["absolute_tolerance"]))
