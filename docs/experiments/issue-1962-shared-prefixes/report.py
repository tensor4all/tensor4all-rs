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
CASES += cases(("spread16", "spread64"), ["flat", "flat_wide", "flat_b16", "flat_b64"])
CONTROL_CASES = cases(("comb", "binary"), CONTROLS)

# The timed processes in the order run.sh starts them; each has one record STATE, RUN and END, in this order.
PROCESSES = [
    (side, threads, r, trees)
    for r in range(1, ROUNDS + 1)
    for threads in (1, 4)
    for side in (SIDES if r % 2 else SIDES[::-1])
    for trees in ("comb+binary", "hub", "spread16+spread64")
]
RECORDS = [(kind, *process) for process in PROCESSES for kind in ("STATE", "RUN", "END")]
# The points of one call on each tree.
POINTS = {"comb": 100_000, "binary": 100_000, "hub": 10_000, "spread16": 10_000, "spread64": 10_000}
SUMMARIES = [
    (*process, tree, bond, POINTS[tree], process[1])
    for process in PROCESSES
    for tree in process[3].split("+")
    for bond in (16, 64, 128)
]
# The (points, repetition) of every sample of one case, side and round.
SAMPLES = {
    (*case, side, r): [(POINTS[case[0]], rep) for rep in range(REPS)]
    for case in CASES + CONTROL_CASES
    for side in SIDES
    for r in range(1, ROUNDS + 1)
}


def parse(path):
    """Reads the records, samples and value summaries of a log.

    A sample is `(points, repetition, wall)`. It belongs to the process whose RUN and END records surround it; one
    that is unreadable, outside a process, or of another tree or thread count is returned as stray.
    """
    samples, stray, records, busy, loads, modes, values = defaultdict(list), [], [], [], [], set(), []
    process = None
    complete = False
    mode = r"governor (\S+) boost (\S+)"
    with open(path) as log:
        for line in log:
            if m := re.match(r"(STATE|RUN|END) (\w+) threads (\d+) round (\d+) trees (\S+)", line):
                named = (m[2], int(m[3]), int(m[4]), m[5])
                process = named if m[1] == "RUN" else None
                if m[1] == "STATE":
                    measured = re.search(rf" load1 ([\d.]+) l3_busy_cpus ([\d.]+) {mode}", line)
                elif m[1] == "END":
                    measured = re.search(rf" load1 ([\d.]+)() {mode}", line)
                else:
                    records.append(("RUN", *named))
                    continue
                if measured:
                    records.append((m[1], *named))
                    loads.append(float(measured[1]))
                    modes.add((measured[3], measured[4]))
                    if m[1] == "STATE":
                        busy.append(float(measured[2]))
            elif " wall " in line:
                m = re.fullmatch(r"\s+(\w+) chi (\d+) N (\d+) threads (\d+) rep (\d+) (\w+) wall ([\d.]+) s .*\n?", line)
                if m and process and int(m[4]) == process[1] and m[1] in process[3].split("+"):
                    key = (m[1], int(m[2]), int(m[4]), m[6], process[0], process[2])
                    samples[key].append((int(m[3]), int(m[5]), float(m[7]) * 1e3))
                else:
                    stray.append(line.strip())
            elif m := re.match(r"SUMMARY (\w+) chi (\d+) N (\d+) threads (\d+) .*max_rel_diff (\S+)", line):
                values.append(((*(process or ()), m[1], int(m[2]), int(m[3]), int(m[4])), float(m[5])))
            complete |= line.startswith("COMPLETE")
    return samples, stray, records, busy, loads, modes, values, complete


def compare(walls, case, rng):
    """Median and quartiles of all samples per side, then the paired ratio base/cand and its 95 % bootstrap interval."""
    rounds = range(1, ROUNDS + 1)
    samples = [[wall for r in rounds for wall in walls[*case, side, r]] for side in SIDES]
    ratios = [median(walls[*case, "base", r]) / median(walls[*case, "cand", r]) for r in rounds]
    boot = sorted(median(rng.choices(ratios, k=ROUNDS)) for _ in range(10_000))
    stats = [x for s in samples for x in (median(s), *quantiles(s, n=4)[::2])]
    return [*stats, median(ratios), boot[249], boot[9749]]


def report(log, table):
    samples, stray, records, busy, loads, modes, values, complete = parse(log)
    everything = CASES + CONTROL_CASES
    found_samples = {key: sorted(sample[:2] for sample in group) for key, group in samples.items()}
    wrong = [key for key in SAMPLES | found_samples if found_samples.get(key) != SAMPLES.get(key)]
    before, after = (sum(record[0] == kind for record in records) for kind in ("STATE", "END"))
    problems = [
        (records != RECORDS, f"{before} STATE and {after} END records, not one of each per process in the registered order"),
        ([key for key, _ in values] != SUMMARIES, f"{len(values)} value summaries, not one per configuration"),
        (
            wrong,
            f"{len(wrong)} sample groups without exactly the repetitions 0 to {REPS - 1} at the registered point count,"
            f" first {wrong[:3]}",
        ),
        (stray, f"{len(stray)} sample lines unreadable or outside their process, first {stray[:1]}"),
        (not complete, "no COMPLETE line"),
    ]
    if found := "; ".join(text for bad, text in problems if bad):
        print(f"Verdict: **INCONCLUSIVE** (incomplete run: {found})")
        sys.exit(1)
    walls = {key: [wall for *_, wall in group] for key, group in samples.items()}
    largest = max(value for _, value in values)
    rng = random.Random(1962)
    results = {case: compare(walls, case, rng) for case in everything}
    with open(table, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("tree bond threads arm base_ms base_q1 base_q3 cand_ms cand_q1 cand_q3 ratio ci_low ci_high".split())
        out.writerows([*case, *(f"{x:.4f}" for x in row)] for case, row in results.items())

    controls = [results[case][6] for case in CONTROL_CASES]
    mean = geometric_mean(controls)
    highest_busy, load = max(busy), max(loads)
    validity = [
        ("processes with one record before and one after", before, f"{len(PROCESSES)}", before == after == len(PROCESSES)),
        (
            f"sample groups with exactly the repetitions 0 to {REPS - 1} at the registered point count",
            len(SAMPLES) - len(wrong),
            f"{len(SAMPLES)}",
            not wrong,
        ),
        ("CPUs busy on cores 0–7 before a process, highest", highest_busy, "≤ 1.0", highest_busy <= 1.0),
        ("machine-wide 1-minute load before or after a process, highest", load, "≤ 6", load <= 6),
        ("distinct governor and boost settings", len(modes), "1", len(modes) == 1),
        ("control ratios, geometric mean", mean, "0.97–1.03", 0.97 <= mean <= 1.03),
        ("control ratios, lowest", min(controls), "≥ 0.85", min(controls) >= 0.85),
        ("control ratios, highest", max(controls), "≤ 1.15", max(controls) <= 1.15),
    ]
    ratio, low, high = results[PRIMARY][6:]
    width = (high - low) / ratio
    resolved = width <= RESOLVED_WIDTH
    slower = [case for case in CASES if case != PRIMARY and results[case][8] < OTHER_FLOOR]
    wide = [case for case in CASES if results[case][8] - results[case][7] > RESOLVED_WIDTH * results[case][6]]
    values_agree = largest <= VALUE_TOLERANCE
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
    rows = [(f"validity: {name}", f"{value:.3g}" if isinstance(value, float) else str(value), need, ok) for name, value, need, ok in validity]
    rows += [
        ("values: largest difference between arms, relative to max abs f", f"{largest:.1e}", "≤ 1e-10", values_agree),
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
