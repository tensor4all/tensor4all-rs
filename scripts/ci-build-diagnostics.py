#!/usr/bin/env python3
"""Record bounded Cargo diagnostics, build/post-build time, and the compile and suite budgets."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

# Nextest's own measure of the suite it ran: "Summary [  79.365s] 3662 tests run".
SUITE_SUMMARY = re.compile(r"\s*Summary \[\s*([0-9.]+)s\]")
# One nextest result line, e.g.
# "        PASS [   0.341s] (2/2) tensor4all-treetn::integration test_name".
TEST_RESULT = re.compile(
    r"^\s*(?:(?:TRY\s+\d+\s+)?(?:PASS|FAIL|LEAK|LEAK-FAIL|SLOW|RETRY|TIMEOUT|ABORT)"
    r"|FLAKY\s+\d+/\d+)\s+\[\s*([0-9.]+)s\]"
    r"\s+(?:\(\s*[^()]*\s*\)\s+)?(.+?)\s*$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-seconds", type=float,
                        help="fail when the reported suite execution time exceeds this")
    parser.add_argument("--compile-budget-seconds", type=float,
                        help="fail when the build time exceeds this")
    parser.add_argument("--cargo-lock-changed", action="store_true",
                        help="Cargo.lock differs from the base revision; report an over-budget "
                             "compile time as a warning instead of a failure")
    parser.add_argument("--test-limit-seconds", type=float,
                        help="soft per-test limit; a slower test needs a --slow-test-reason, "
                             "and twice this limit always fails")
    parser.add_argument("--slow-test-reason", action="append", default=[],
                        metavar="TEST=REASON",
                        help="written reason allowing TEST between the soft and hard per-test limits")
    parser.add_argument("name")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a command is required")
    slow_reasons = {}
    for entry in args.slow_test_reason:
        test, separator, reason = entry.partition("=")
        if not separator or not test or not reason:
            parser.error("--slow-test-reason must be TEST=REASON")
        slow_reasons[test] = reason
    directory = Path(os.environ.get("CI_BUILD_DIAGNOSTICS", "target/ci-build-diagnostics"))
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("CARGO_LOG", "cargo::core::compiler::fingerprint=info")
    rustc = subprocess.run(["rustc", "-Vv"], capture_output=True, text=True, check=True).stdout
    cpu_model = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu_model = next((line.partition(":")[2].strip()
                          for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")), cpu_model)
    started = time.monotonic()
    build_finished = None
    suite_seconds = None
    tail = deque(maxlen=200)
    fingerprints = []
    compiled = []
    fresh = []
    test_seconds = {}
    with (directory / f"{args.name}.log").open("w") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, env=env)
        for line in process.stdout:
            elapsed = time.monotonic() - started
            clean = re.sub(r"\x1b\[[0-9;]*m", "", line).rstrip()
            log.write(f"[{elapsed:.3f}s] {clean}\n")
            tail.append(clean)
            if "Finished" in clean and "target(s) in" in clean:
                build_finished = elapsed
            summary_match = SUITE_SUMMARY.match(clean)
            if summary_match:
                suite_seconds = float(summary_match.group(1))
            test_match = TEST_RESULT.match(clean)
            if test_match:
                test, seconds = test_match.group(2), float(test_match.group(1))
                test_seconds[test] = max(seconds, test_seconds.get(test, 0.0))
            if "fingerprint" in clean and len(fingerprints) < 60:
                fingerprints.append(clean)
            if clean.lstrip().startswith("Compiling "):
                compiled.append(clean.strip())
            if clean.lstrip().startswith("Fresh "):
                fresh.append(clean.strip())
        returncode = process.wait()
    elapsed = time.monotonic() - started
    budget_exceeded = (args.budget_seconds is not None and suite_seconds is not None
                       and suite_seconds > args.budget_seconds)
    compile_budget_exceeded = (args.compile_budget_seconds is not None
                               and build_finished is not None
                               and build_finished > args.compile_budget_seconds)
    compile_budget_advisory_reasons = []
    if compile_budget_exceeded:
        if not fresh:
            compile_budget_advisory_reasons.append("cold cache (no Fresh lines)")
        if args.cargo_lock_changed:
            compile_budget_advisory_reasons.append("Cargo.lock changed from the base revision")
    compile_budget_advisory = bool(compile_budget_advisory_reasons)
    slowest = sorted(test_seconds.items(), key=lambda item: (-item[1], item[0]))[:10]
    hard_limit = (None if args.test_limit_seconds is None
                  else 2.0 * args.test_limit_seconds)
    hard_limit_violations = []
    unexplained_slow = []
    if args.test_limit_seconds is not None:
        for test, seconds in test_seconds.items():
            if seconds > hard_limit:
                hard_limit_violations.append((test, seconds))
            elif seconds > args.test_limit_seconds and test not in slow_reasons:
                unexplained_slow.append((test, seconds))
        hard_limit_violations.sort(key=lambda item: (-item[1], item[0]))
        unexplained_slow.sort(key=lambda item: (-item[1], item[0]))
    test_limit_exceeded = bool(hard_limit_violations or unexplained_slow)
    summary = {"command": command, "elapsed_seconds": elapsed,
               "build_finished_seconds": build_finished,
               "post_build_seconds": None if build_finished is None else elapsed - build_finished,
               "suite_seconds": suite_seconds, "budget_seconds": args.budget_seconds,
               "budget_exceeded": budget_exceeded,
               "compile_budget_seconds": args.compile_budget_seconds,
               "compile_budget_exceeded": compile_budget_exceeded,
               "compile_budget_advisory": compile_budget_advisory,
               "compile_budget_advisory_reasons": compile_budget_advisory_reasons,
               "cargo_lock_changed": args.cargo_lock_changed,
               "test_limit_seconds": args.test_limit_seconds,
               "slow_test_reasons": slow_reasons,
               "slowest_tests": [{"test": test, "seconds": seconds} for test, seconds in slowest],
               "hard_limit_violations": [{"test": test, "seconds": seconds}
                                         for test, seconds in hard_limit_violations],
               "unexplained_slow": [{"test": test, "seconds": seconds}
                                    for test, seconds in unexplained_slow],
               "returncode": returncode, "compiled": compiled, "fresh": fresh,
               "fingerprints_first_60": fingerprints,
               "rustc": rustc, "cpu_model": cpu_model, "cpu_count": os.cpu_count(),
               "parallelism": {key: env.get(key) for key in
                               ("CARGO_BUILD_JOBS", "NEXTEST_TEST_THREADS", "OMP_NUM_THREADS",
                                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")}}
    (directory / f"{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("compiled", "fresh", "fingerprints_first_60")}, indent=2))
    if args.test_limit_seconds is not None:
        print(f"Ten slowest tests (limit {args.test_limit_seconds:g}s, "
              f"hard fail above {hard_limit:g}s):")
        for rank, (test, seconds) in enumerate(slowest, 1):
            if seconds > hard_limit:
                note = "  [above twice the limit]"
            elif seconds > args.test_limit_seconds:
                reason = slow_reasons.get(test)
                note = f"  [reason: {reason}]" if reason else "  [no written reason]"
            else:
                note = ""
            print(f"  {rank:2d}. {seconds:8.3f}s  {test}{note}")
        if test_seconds == {}:
            print("error: a per-test limit was requested but no nextest test lines were found",
                  file=sys.stderr)
    print(f"Observed Cargo Compiling lines: {len(compiled)}; Fresh lines: {len(fresh)}")
    print("\n".join(fingerprints))
    print("\n".join(list(tail)[-200 if returncode else -30:]))
    if returncode != 0:
        # The command's own failure is the primary signal; the budget verdict is
        # still recorded in the JSON next to it.
        return returncode
    if args.compile_budget_seconds is not None:
        if build_finished is None:
            print("error: a compile-time budget was requested but no Cargo Finished line was found",
                  file=sys.stderr)
            return 2
        if compile_budget_exceeded:
            if compile_budget_advisory:
                print(f"warning: the build took {build_finished:.1f}s, above its "
                      f"{args.compile_budget_seconds:.0f}s budget, but the compile-time budget "
                      f"is advisory here because {'; '.join(compile_budget_advisory_reasons)}; "
                      f"reporting it as a warning only", file=sys.stderr)
            else:
                print(f"error: the build took {build_finished:.1f}s, above its "
                      f"{args.compile_budget_seconds:.0f}s budget; reduce what the job compiles "
                      f"(CONTRIBUTING.md, CI time budget)", file=sys.stderr)
                return 2
    if args.budget_seconds is not None:
        if suite_seconds is None:
            print("error: a suite budget was requested but no nextest summary line was found",
                  file=sys.stderr)
            return 2
        if budget_exceeded:
            print(f"error: the suite ran for {suite_seconds:.1f}s, above its "
                  f"{args.budget_seconds:.0f}s budget; move the slow test into the scheduled "
                  f"heavy-tests workflow (CONTRIBUTING.md, CI time budget)", file=sys.stderr)
            return 2
    if args.test_limit_seconds is not None:
        if not test_seconds:
            return 2
        for test, seconds in hard_limit_violations:
            print(f"error: test {test} took {seconds:.3f}s, above twice the "
                  f"{args.test_limit_seconds:g}s per-test limit ({hard_limit:g}s)",
                  file=sys.stderr)
        for test, seconds in unexplained_slow:
            print(f"error: test {test} took {seconds:.3f}s, above the "
                  f"{args.test_limit_seconds:g}s per-test limit with no written reason",
                  file=sys.stderr)
        if test_limit_exceeded:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
