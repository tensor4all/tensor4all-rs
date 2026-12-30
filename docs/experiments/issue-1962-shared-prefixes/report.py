#!/usr/bin/env python3
"""Applies the gates of docs/worklogs/2026-12-30-1962-shared-prefixes.md to one log of run.sh.

Usage: report.py <run.log> <results.csv>   (prints the Markdown report)
"""
import csv
import random
import re
import sys
from collections import defaultdict
from statistics import geometric_mean, median, quantiles

ROUNDS, REPS = 10, 3
PRIMARY = ("binary", 128, 1, "flat_wide")
PRIMARY_FLOOR, OTHER_FLOOR, RESOLVED_WIDTH, VALUE_TOLERANCE = 1.3, 0.95, 0.2, 1e-10
SIDES = ("base", "cand")
CONTROLS = ["ref", "ref_fixed", "ref_noshare"]
ARMS = ["flat", "flat_wide", *(f"flat_b{4**k}" for k in range(1, 9)), "cand", "cand_wide"]


def cases(trees, arms):
    return [(tree, bond, n, arm) for tree in trees for bond in (16, 64, 128) for n in (1, 4) for arm in arms]


CASES = cases(("comb", "binary"), ARMS) + cases(("hub",), ["flat", "flat_wide"])
CONTROL_CASES = cases(("comb", "binary"), CONTROLS)


def parse(path):
    walls, states, ends, values = defaultdict(list), [], [], []
    side = threads = round_ = None
    complete = False
    with open(path) as log:
        for line in log:
            if m := re.match(r"RUN (\w+) threads (\d+) round (\d+)", line):
                side, threads, round_ = m[1], int(m[2]), int(m[3])
            elif m := re.match(r"\s+(\w+) chi (\d+) N \d+ threads (\d+) rep \d+ (\w+) wall ([\d.]+) s", line):
                walls[m[1], int(m[2]), int(m[3]), m[4], side, round_].append(float(m[5]) * 1e3)
            elif m := re.match(r"STATE .* load1 ([\d.]+) l3_busy_cpus ([\d.]+) governor (\S+) boost (\S+)", line):
                states.append((float(m[1]), float(m[2]), m[3], m[4]))
            elif m := re.match(r"END load1 ([\d.]+)", line):
                ends.append(float(m[1]))
            elif m := re.search(r"max_rel_diff (\S+)", line):
                values.append(float(m[1]))
            complete |= line.startswith("COMPLETE")
    return walls, states, ends, values, complete


def compare(walls, case, rng):
    """Median and quartiles of all samples per side, then the paired ratio base/cand and its 95 % bootstrap interval."""
    rounds = range(1, ROUNDS + 1)
    samples = [[wall for r in rounds for wall in walls[*case, side, r]] for side in SIDES]
    ratios = [median(walls[*case, "base", r]) / median(walls[*case, "cand", r]) for r in rounds]
    boot = sorted(median(rng.choices(ratios, k=ROUNDS)) for _ in range(10_000))
    stats = [x for s in samples for x in (median(s), *quantiles(s, n=4)[::2])]
    return [*stats, median(ratios), boot[249], boot[9749]]


def report(log, table):
    walls, states, ends, values, complete = parse(log)
    everything = CASES + CONTROL_CASES
    missing = [
        (*case, side, r)
        for case in everything
        for side in SIDES
        for r in range(1, ROUNDS + 1)
        if len(walls.get((*case, side, r), [])) != REPS
    ]
    if missing or not complete:
        print(f"Verdict: **INCONCLUSIVE** (incomplete run: {len(missing)} sample groups missing, first {missing[:3]})")
        return
    rng = random.Random(1962)
    results = {case: compare(walls, case, rng) for case in everything}
    with open(table, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("tree bond threads arm base_ms base_q1 base_q3 cand_ms cand_q1 cand_q3 ratio ci_low ci_high".split())
        out.writerows([*case, *(f"{x:.4f}" for x in row)] for case, row in results.items())

    controls = [results[case][6] for case in CONTROL_CASES]
    mean = geometric_mean(controls)
    busy = max(state[1] for state in states)
    load = max(*ends, *(state[0] for state in states))
    modes = len({state[2:] for state in states})
    validity = [
        ("CPUs busy on cores 0–7 before a process, highest", busy, "≤ 1.0", busy <= 1.0),
        ("machine-wide 1-minute load before or after a process, highest", load, "≤ 6", load <= 6),
        ("distinct governor and boost settings", modes, "1", modes == 1),
        ("control ratios, geometric mean", mean, "0.97–1.03", 0.97 <= mean <= 1.03),
        ("control ratios, lowest", min(controls), "≥ 0.85", min(controls) >= 0.85),
        ("control ratios, highest", max(controls), "≤ 1.15", max(controls) <= 1.15),
    ]
    ratio, low, high = results[PRIMARY][6:]
    width = (high - low) / ratio
    resolved = width <= RESOLVED_WIDTH
    slower = [case for case in CASES if case != PRIMARY and results[case][8] < OTHER_FLOOR]
    wide = [case for case in CASES if results[case][8] - results[case][7] > RESOLVED_WIDTH * results[case][6]]
    values_agree = max(values) <= VALUE_TOLERANCE
    if not all(ok for *_, ok in validity):
        verdict = "INCONCLUSIVE** (a validity gate failed)"
    elif low < PRIMARY_FLOOR or not resolved:
        verdict = "NOT PROMOTED** (the primary gate failed)"
    elif slower or not values_agree:
        verdict = "NOT PROMOTED** (a non-regression or value gate failed)"
    else:
        verdict = "PASS**"

    def names(some):
        return "; ".join(" ".join(map(str, case)) for case in some) or "none"

    print(f"Verdict: **{verdict}\n\n| gate | measured | required | |\n|---|---|---|---|")
    rows = [(f"validity: {name}", f"{value:.3g}", need, ok) for name, value, need, ok in validity]
    rows += [
        ("values: largest difference between arms, relative to max abs f", f"{max(values):.1e}", "≤ 1e-10", values_agree),
        ("primary: lower end of the interval", f"{low:.2f} (ratio {ratio:.2f})", f"≥ {PRIMARY_FLOOR}", low >= PRIMARY_FLOOR),
        ("primary: width of the interval over the ratio", f"{width:.2f}", f"≤ {RESOLVED_WIDTH}", resolved),
        (f"non-regression: cases with the upper end below {OTHER_FLOOR}", f"{len(slower)} of {len(CASES) - 1}", "0", not slower),
    ]
    for name, value, need, ok in rows:
        print(f"| {name} | {value} | {need} | {'pass' if ok else 'FAIL'} |")
    print(f"\nSlower beyond the floor: {names(slower)}.\n\nInterval wider than {RESOLVED_WIDTH:.0%} of the ratio, not resolved: {names(wide)}.\n")
    print("| tree | bond | threads | arm | before (ms) | quartiles | after (ms) | quartiles | before/after | 95 % interval |")
    print("|" + "---|" * 10)
    for case, (b, b1, b3, c, c1, c3, r, lo, hi) in results.items():
        print(
            f"| {' | '.join(map(str, case))} | {b:.1f} | {b1:.1f}–{b3:.1f} | {c:.1f} | {c1:.1f}–{c3:.1f}"
            f" | {r:.2f} | {lo:.2f}–{hi:.2f} |"
        )


if __name__ == "__main__":
    report(*sys.argv[1:])
