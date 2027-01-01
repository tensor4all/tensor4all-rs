#!/usr/bin/env python3
"""Reproducible Linux #1127 full-gate summation experiment (standard library only).

Run from a clean, committed checkout on a dedicated Linux host. Configure host
isolation yourself: every visible userspace thread must exclude the measured
CPU and its SMT siblings; observers must also exclude those protected CPUs.
The runner pins itself to observers, builds release once, freezes provenance,
and launches fresh one-CPU processes. It never changes other process affinities
or system configuration. /proc must expose every host process (no hidepid/PID
container namespace). Inaccessible audits invalidate the experiment. Inherited LD_PRELOAD and
LD_LIBRARY_PATH overrides are unsupported and rejected.

The launch affinity must include measured and observer CPUs. Ancestors/agents
stay on observers; explicitly widen only this launch, then it confines itself.
Choose both sets from this host's thread_siblings_list; the setup instructions
in benchmarks/README.md ("ACI summation gate (#1127)") explain how to exclude
the measured CPU and every SMT sibling from observers. Do not copy CPU numbers
from another host.
Where nothing may be compiled on the benchmark host, --build-only builds on
another machine and --prebuilt DIR measures that binary without calling Cargo.
--audit-only runs the host checks alone, without a build or samples. Processes
of the node itself (real user root) may run on the protected CPUs; they are
recorded, and refused above 1 % of a core there over the run.
--smoke checks plumbing only. --prepare-only records build/preflight without
measurements. Neither can PASS. --analyze DIR checks saved records without
building, host preflight, or Linux; it never changes the frozen protocol/raw data.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time

THREADS = ("RAYON_NUM_THREADS", "BLAS_NUM_THREADS", "OMP_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "TENFERRO_NUM_THREADS")
METHODS = ("aci", "sequential", "balanced", "density", "exact", "exact_truncate")
CHECKSUM_FIELDS = ("sum_re", "sum_im", "sum_sq", "maxabs", "weighted_re", "weighted_im")
BUILD_COMMAND = ["cargo", "build", "--locked", "--release", "-p", "tensor4all-benchmarks",
                 "--example", "sum_benchmark", "--message-format=json", "--features", "fourier"]
# Library target whose resolved package and features identify the CPU backend.
CPU_BACKEND_TARGET = "tenferro_cpu"
# Files a --build-only directory holds and a --prebuilt run copies into its evidence.
PREBUILT_FILES = ("sum_benchmark", "build.json", "build.stdout", "build.stderr")
PROC_CPUINFO = Path("/proc/cpuinfo")
# rustc x86-64 target features whose /proc/cpuinfo flag has another name.
CPUINFO_FLAGS = {"cmpxchg16b": "cx16", "lzcnt": "abm", "sha": "sha_ni", "sse3": "pni", "avxvnni": "avx_vnni",
                 **{"avx512" + name: "avx512_" + name
                    for name in ("bf16", "bitalg", "fp16", "vbmi2", "vnni", "vp2intersect", "vpopcntdq")}}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value, mode="x"):
    with Path(path).open(mode) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def source_digest(repo):
    result = hashlib.sha256()
    paths = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"]).split(b"\0")
    for name in sorted(filter(None, paths)):
        path = repo / os.fsdecode(name)
        if not path.is_file() or (path.is_symlink() and not path.resolve().is_relative_to(repo.resolve())):
            raise ValueError(f"cannot freeze tracked source {path}")
        result.update(name + b"\0" + digest(path).encode() + b"\0")
    return result.hexdigest()


def clean_checkout(repo):
    if git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("clean committed checkout required (including untracked files)")
    return {"commit": git(repo, "rev-parse", "HEAD"), "source_sha256": source_digest(repo),
            "cargo_lock_sha256": digest(repo / "Cargo.lock")}


def cargo_config_snapshot(repo):
    cargo_home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    if not cargo_home.is_absolute():
        cargo_home = repo / cargo_home
    directories = [cargo_home, *(parent / ".cargo" for parent in (repo, *repo.parents))]
    paths = {directory.joinpath(name).resolve() for directory in directories for name in ("config", "config.toml")}
    snapshot = {}
    for path in sorted(paths):
        try:
            snapshot[str(path)] = digest(path)
        except FileNotFoundError:
            snapshot[str(path)] = None
    return snapshot


def provenance(repo, binary, manifest):
    build_environment(dict(os.environ), "unrecorded")
    build = json.loads(Path(manifest).read_text())
    # A prebuilt binary keeps the configuration hashes of the machine that built
    # it; this host's Cargo configuration cannot affect a run without a build.
    configs = build.get("cargo_config_sha256") if build.get("build_only") else cargo_config_snapshot(repo)
    current = clean_checkout(repo) | {"cargo_config_sha256": configs}
    for key in ("commit", "source_sha256", "cargo_lock_sha256", "cargo_config_sha256"):
        if build.get(key) != current[key]:
            raise ValueError(f"build provenance mismatch: {key}")
    if (build.get("profile") != "release" or not valid_cpu_backend(build.get("cpu_backend"))
            or not isinstance(build.get("features"), list) or not build.get("build_command")
            or build.get("binary_sha256") != digest(binary)):
        raise ValueError("invalid release build provenance or binary hash")
    return current | {"binary_sha256": digest(binary), "build_sha256": digest(manifest),
                      "binary": str(binary), "build": build}


def check_immutable(repo, binary, manifest, frozen):
    if provenance(repo, binary, manifest) != frozen:
        raise ValueError("checkout, build record or binary changed during experiment")


def frequency_ratio_ceiling(time_ratio_limit):
    """Largest frequency spread a run may show for a `time_ratio_limit` gate.

    Run time scales at most like 1/frequency, so arms measured `r` apart in
    frequency can differ by `1/r` in time from the clock alone. At
    `r = time_ratio_limit ** -0.5` the clock can explain at most half of the
    gate's (logarithmic) gap, so a PASS cannot come from frequency alone.
    """
    return time_ratio_limit ** -0.5


def make_protocol(repetitions=5, prime_seconds=2.0, smoke=False, **limits):
    cases = [dict(family="fourier", size=n, terms=2 ** n, input_seed=seed)
             for n, seed in ((4, 0), (5, 0), (6, 0), (6, 1), (6, 2))]
    cases += [dict(family=family, size=12, terms=n, input_seed=0)
              for family in ("smooth", "random", "mixed") for n in (8, 16, 32, 64)]
    if smoke:
        cases = [dict(family="fourier", size=2, terms=4, input_seed=0),
                 dict(family="mixed", size=4, terms=4, input_seed=0)]
    protocol = dict(schema_version=1, cases=cases, repetitions=repetitions,
                prime_seconds=prime_seconds, smoke=smoke, prepare_only=False,
                relative_error_limit=1e-8, maxabs_error_limit=1e-8,
                cancellation_fraction_min=0.1, time_ratio_limit=0.8,
                max_relative_mad=0.20, max_idle_busy_fraction=0.02,
                max_external_busy_fraction=0.02, max_node_process_fraction=0.01,
                max_frequency_ratio=None,
                idle_seconds=0.5, timeout_seconds=900.0,
                bootstrap_samples=2000, bootstrap_seed=1127,
                selection="fastest median config with every repeat accurate; paired bootstrap reselects configs and pairwise order",
                thread_env=dict.fromkeys(THREADS, "1")) | limits
    if protocol["max_frequency_ratio"] is None:
        protocol["max_frequency_ratio"] = frequency_ratio_ceiling(protocol["time_ratio_limit"])
    return protocol


def configurations(case, prime_seconds):
    base = case | dict(aci_seed=0, tolerance=1e-10, cutoff=1e-20, prime_seconds=prime_seconds)
    for method in METHODS:
        values = (1e-8, 1e-10) if method == "aci" else ((None,) if method == "exact" else (1e-16, 1e-20))
        for value in values:
            config = base | {"method": method}
            if method == "aci":
                config["tolerance"] = value
            elif method != "exact":
                config["cutoff"] = value
            yield config


def schedule(protocol):
    for repetition in range(protocol["repetitions"]):
        for case in protocol["cases"]:
            arms = list(configurations(case, protocol["prime_seconds"]))
            # Reverse each round so an arm is not consistently first or last.
            if repetition % 2:
                arms.reverse()
            for config in arms:
                yield repetition, config


def parse_cpu_set(value):
    cpus = set()
    try:
        for part in value.split(","):
            bounds = part.split("-")
            if len(bounds) == 1:
                low = high = int(bounds[0])
            elif len(bounds) == 2:
                low, high = map(int, bounds)
            else:
                raise ValueError()
            if low < 0 or high < low:
                raise ValueError()
            cpus.update(range(low, high + 1))
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid CPU list: {value!r}") from error
    if not cpus:
        raise ValueError("CPU list must not be empty")
    return cpus


def validate_cpus(system, measured, observers, allowed, siblings):
    if system != "Linux":
        raise ValueError("Linux is required for measurement; use --analyze on other hosts")
    if measured < 0 or measured not in allowed or not observers or not observers <= allowed:
        raise ValueError("launch affinity must include measured + observer CPUs (use taskset on this launch only); nonempty observers required")
    if measured not in siblings or observers & siblings:
        raise ValueError("observers must exclude measured CPU and all its SMT siblings")


def status_affinity(path):
    for line in path.read_text().splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return parse_cpu_set(line.split(":", 1)[1].strip())
    raise ValueError(f"cannot verify affinity: {path}")


def is_node_process(status):
    """Whether this thread belongs to the node itself: its real user is root.

    Examples are `slurmstepd` and the root services. Programs of ordinary users
    keep their own real user, also when they are setuid. If the runner is root
    itself, its user proves nothing and no process qualifies.
    """
    if os.getuid() == 0:
        return False
    return any(line.split()[1] == "0" for line in status.read_text().splitlines() if line.startswith("Uid:"))


def process_usage(folder):
    """Name, start time and CPU time so far of a process, exited threads included."""
    head, fields = (folder / "stat").read_text().rsplit(") ", 1)
    fields = fields.split()
    return dict(name=head.split("(", 1)[1], start_ticks=int(fields[19]),
                cpu_seconds=(int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"))


def node_processes(tasks):
    """One entry for each accepted node process among the audited threads."""
    found = {}
    for task in tasks:
        if "node_process" in task:
            usage = task["node_process"]
            entry = found.setdefault((task["pid"], usage["start_ticks"]),
                                     dict(pid=task["pid"], executable=task["executable"], affinity=[]) | usage)
            entry["affinity"] = sorted({*entry["affinity"], *task["affinity"]})
    return [found[key] for key in sorted(found)]


def audit_affinities(proc, observers, protected, worker_pid=None, worker_cpu=None, failures=None):
    """Affinity of every visible userspace thread.

    A thread that can run on a protected CPU raises, unless the caller passes a
    `failures` list to collect all of them. The threads of node processes are
    accepted and marked with `node_process`, which holds the CPU time of their
    process; `node_process_usage` limits it over the run.
    """
    observations = []
    for folder in sorted(proc.iterdir()):
        if not folder.name.isdigit():
            continue
        try:
            command = (folder / "cmdline").read_bytes()
            if not command:
                # Empty argv also occurs in userspace; prove PF_KTHREAD or an
                # exited zombie from /proc/stat before excluding a task.
                fields = (folder / "stat").read_text().rsplit(") ", 1)[1].split()
                if fields[0] == "Z" or int(fields[6]) & 0x00200000:
                    continue
            usage = None
            for task in sorted((folder / "task").iterdir()):
                try:
                    affinity = status_affinity(task / "status")
                except (FileNotFoundError, ProcessLookupError):
                    # A thread that exits after the listing cannot run on the
                    # protected CPUs afterwards; /proc/stat counters catch any
                    # noise it caused before exiting.
                    if task.exists():
                        raise
                    continue
                worker = int(folder.name) == worker_pid
                if worker and affinity != ({worker_cpu} if worker_cpu is not None else protected):
                    raise ValueError(f"worker thread {task.name} affinity {sorted(affinity)}")
                overlaps = not worker and bool(affinity & protected)
                try:
                    accepted = overlaps and is_node_process(task / "status")
                except (FileNotFoundError, ProcessLookupError):
                    if task.exists():
                        raise
                    continue
                if accepted and usage is None:
                    usage = process_usage(folder)
                executable = os.fsdecode(command.split(b"\0", 1)[0])
                if overlaps and not accepted:
                    message = f"userspace thread {folder.name}/{task.name} ({executable}) can run on protected CPUs: {sorted(affinity)}"
                    if failures is None:
                        raise ValueError(message)
                    failures.append(message)
                observations.append(dict(pid=int(folder.name), tid=int(task.name),
                                         executable=executable,
                                         command_sha256=hashlib.sha256(command).hexdigest(),
                                         affinity=sorted(affinity)) | (dict(node_process=usage) if accepted else {}))
        except (FileNotFoundError, ProcessLookupError):
            if folder.exists():
                raise ValueError(f"cannot audit process/thread in {folder}")
        except PermissionError as error:
            raise ValueError(f"inaccessible /proc affinity audit: {folder}: {error}") from error
    if not observations:
        raise ValueError("no auditable userspace processes in /proc")
    return observations


def compact_affinity_audit(tasks, worker_pid, cpu, protected):
    workers = [task for task in tasks if task["pid"] == worker_pid]
    return dict(monotonic=time.monotonic(), tasks_sha256=hashlib.sha256(canonical(tasks).encode()).hexdigest(),
                task_count=len(tasks), worker_thread_count=len(workers),
                worker_cpus=sorted({core for task in workers for core in task["affinity"]}),
                node_protected_thread_count=sum("node_process" in task for task in tasks),
                other_protected_thread_count=sum(bool(set(task["affinity"]) & protected)
                                                 for task in tasks if task["pid"] != worker_pid
                                                 and "node_process" not in task))


def finite(value, name, minimum=0.0, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum or (positive and value == 0)):
        raise ValueError(f"invalid finite numeric field: {name}")
    return value


def validate_result(output, config, commit):
    try:
        result = json.loads(output)
        if not isinstance(result, dict):
            raise ValueError("worker result must be one JSON object")
        if (result["schema_version"] != 1 or result["config"] != config
                or result["build_commit"] != commit or result["release"] is not True
                or result["scalar"] != "c64" or result["thread_env"] != dict.fromkeys(THREADS, "1")
                or result["terms"] != config["terms"]
                or result["sites"] != config["size"] + (3 if config["family"] == "fourier" else 0)):
            raise ValueError("worker configuration/build/thread identity mismatch")
        finite(result["seconds"], "seconds", positive=True)
        average_khz(result["cpu_cycles"], result["seconds"])
        if type(result["max_bond_dim"]) is not int or result["max_bond_dim"] < 1:
            raise ValueError("invalid max_bond_dim")
        for name in ("relative_error", "maxabs_relative_error", "maxabs_error",
                     "cancellation_fraction", "cancellation_maxabs_relative_error"):
            finite(result[name], name)
        if result["cancellation_fraction"] > 1:
            raise ValueError("invalid cancellation fraction")
        for name in ("reference", "checksum"):
            for field in CHECKSUM_FIELDS:
                value = result[name][field]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"invalid {name}.{field}")
            finite(result[name]["sum_sq"], f"{name}.sum_sq")
            finite(result[name]["maxabs"], f"{name}.maxabs", positive=True)
        if config["method"] == "density":
            finite(result["discarded_weight"], "discarded_weight")
        elif result["discarded_weight"] is not None:
            raise ValueError("unexpected discarded weight")
        if (config["method"] == "aci" and not isinstance(result["aci"], dict)) or (config["method"] != "aci" and result["aci"] is not None):
            raise ValueError("invalid ACI diagnostics")
        # JSON permits NaN in Python; reject it in every nested diagnostic too.
        canonical(result)
        return result
    except (KeyError, TypeError, json.JSONDecodeError, OverflowError) as error:
        raise ValueError(f"malformed worker result: {error}") from error


def relative_mad(values):
    median = statistics.median(values)
    return statistics.median(abs(value - median) for value in values) / median


def accurate(result, protocol):
    return (result["relative_error"] <= protocol["relative_error_limit"]
            and result["maxabs_relative_error"] <= protocol["maxabs_error_limit"]
            and result["cancellation_maxabs_relative_error"] <= protocol["maxabs_error_limit"])


def choose(arms, indices):
    selected = min(arms, key=lambda arm: statistics.median(arm["seconds"][i] for i in indices))
    return selected, statistics.median(selected["seconds"][i] for i in indices)


def ratio_intervals(pools, protocol):
    rng = random.Random(protocol["bootstrap_seed"])
    ratios = {"pairwise": [], "density": []}
    n = protocol["repetitions"]
    for _ in range(protocol["bootstrap_samples"]):
        indices = rng.choices(range(n), k=n)
        numerator = choose(pools["aci"], indices)[1]
        pairwise = min(choose(pools[method], indices)[1] for method in ("sequential", "balanced"))
        ratios["pairwise"].append(numerator / pairwise)
        ratios["density"].append(numerator / choose(pools["density"], indices)[1])
    intervals = {}
    for method, values in ratios.items():
        values.sort()
        intervals[method + "_ratio_ci95"] = [values[int(0.025 * len(values))],
                                             values[min(len(values) - 1, math.ceil(0.975 * len(values)) - 1)]]
    return intervals


def measured_frequency_range(rows):
    """[lowest, highest] average kHz of the timed operations of these samples, or None."""
    values = [average_khz(row["result"]["cpu_cycles"], row["result"]["seconds"]) for row in rows if row.get("result")]
    return [min(values), max(values)] if values else None


def frequency_spread(ranges):
    """Highest over lowest frequency across the compared arms, or None if unobserved."""
    ranges = list(ranges)
    if not ranges or any(value is None for value in ranges):
        return None
    return max(high for _, high in ranges) / min(low for low, _ in ranges)


def analyze(protocol, records):
    failures = list(protocol.get("validity_failures", []))
    defaults = make_protocol()
    if protocol["cases"] != defaults["cases"]:
        failures.append("frozen full case grid is required")
    if protocol["repetitions"] < 5 or protocol["prime_seconds"] < 2:
        failures.append("full gate requires >=5 repetitions and >=2s priming")
    for key in ("relative_error_limit", "maxabs_error_limit", "time_ratio_limit",
                "max_relative_mad", "max_idle_busy_fraction", "max_external_busy_fraction",
                "max_node_process_fraction", "max_frequency_ratio"):
        if protocol[key] > defaults[key]:
            failures.append(f"full gate bound weakened: {key}")
    if not protocol["max_frequency_ratio"] <= frequency_ratio_ceiling(protocol["time_ratio_limit"]):
        failures.append("max_frequency_ratio exceeds time_ratio_limit ** -0.5: frequency could explain the time gate")
    if protocol["cancellation_fraction_min"] < 0.1:
        failures.append("full cancellation gate weakened")
    if protocol["bootstrap_samples"] < 2000 or protocol["idle_seconds"] < 0.5:
        failures.append("full gate bootstrap/idle observation weakened")
    for key in ("prime_seconds", "relative_error_limit", "maxabs_error_limit", "time_ratio_limit",
                "max_relative_mad", "max_idle_busy_fraction", "max_external_busy_fraction", "idle_seconds",
                "max_node_process_fraction", "cancellation_fraction_min"):
        finite(protocol[key], key, positive=True)
    expected = {(repetition, canonical(config)) for repetition, config in schedule(protocol)}
    indexed = {}
    for record in records:
        try:
            key = (record["repetition"], canonical(record["config"]))
            if key not in expected or key in indexed:
                raise ValueError("unexpected or duplicate sample")
            indexed[key] = record
            if record.get("error") or record.get("exit_code") != 0:
                raise ValueError(f"failed sample: {record.get('error', record.get('exit_code'))}")
            if record.get("validity_failures"):
                raise ValueError(f"host validity failure: {record['validity_failures']}")
            validate_result(canonical(record["result"]), record["config"], protocol["provenance"]["commit"])
        except (KeyError, TypeError, ValueError) as error:
            failures.append(str(error))
    missing = len(expected - indexed.keys())
    if missing:
        failures.append(f"missing required samples: {missing}")
    if protocol.get("smoke") or protocol.get("prepare_only"):
        failures.append("smoke/prepare-only is not a full promotion experiment")
    summaries, principal, gate_failures = [], [], []
    for case in protocol["cases"]:
        pools = {method: [] for method in METHODS}
        references = set()
        cancellation_fractions = set()
        for config in configurations(case, protocol["prime_seconds"]):
            rows = [indexed.get((i, canonical(config))) for i in range(protocol["repetitions"])]
            if any(row is None or row.get("error") or "result" not in row for row in rows):
                continue
            try:
                results = [validate_result(canonical(row["result"]), config, protocol["provenance"]["commit"]) for row in rows]
                references.update(canonical(result["reference"]) for result in results)
                cancellation_fractions.update(result["cancellation_fraction"] for result in results)
                seconds = [result["seconds"] for result in results]
                dispersion = relative_mad(seconds)
                if dispersion > protocol["max_relative_mad"]:
                    failures.append(f"relative MAD {dispersion} exceeds bound: {canonical(config)}")
                arm = dict(config=config, seconds=seconds, median_seconds=statistics.median(seconds),
                           relative_mad=dispersion, accurate=all(accurate(r, protocol) for r in results),
                           max_relative_error=max(r["relative_error"] for r in results),
                           max_maxabs_relative_error=max(r["maxabs_relative_error"] for r in results),
                           minimum_cancellation_fraction=min(r["cancellation_fraction"] for r in results),
                           peak_rss_kib=max(row.get("peak_rss_kib", 0) for row in rows),
                           frequency_khz=measured_frequency_range(rows))
                summaries.append(arm)
                if arm["accurate"]:
                    pools[config["method"]].append(arm)
            except (ValueError, KeyError, TypeError) as error:
                failures.append(str(error))
        if len(references) > 1 or len(cancellation_fractions) > 1:
            failures.append(f"inconsistent input/oracle identity across methods/repetitions: {canonical(case)}")
        absent = [method for method, arms in pools.items() if not arms]
        if absent:
            failures.append(f"no complete accurate arm for {canonical(case)}: {absent}")
            continue
        selected = {method: choose(arms, range(protocol["repetitions"]))[0] for method, arms in pools.items()}
        if case["family"] == "fourier" and case["size"] == 6:
            row = dict(case=case, selected=selected,
                       frequency_ratio=frequency_spread(arm["frequency_khz"] for arm in selected.values()))
            row |= ratio_intervals(pools, protocol)
            if min(arm["minimum_cancellation_fraction"] for arm in selected.values()) < protocol["cancellation_fraction_min"]:
                gate_failures.append(f"insufficient cancellation: {canonical(case)}")
            for comparison in ("pairwise", "density"):
                if row[comparison + "_ratio_ci95"][1] > protocol["time_ratio_limit"]:
                    gate_failures.append(f"insufficient speed versus {comparison}: {canonical(case)}")
            principal.append(row)
    if len(principal) != 3:
        failures.append("all three principal Fourier seeds are required")
    host = protocol.get("host", {})
    recorded = protocol.get("provenance", {})
    provenance = dict(recorded, started_utc=protocol.get("started_utc"),
                      # A host that measures a prebuilt binary needs no toolchain.
                      toolchain=host.get("toolchain") or recorded.get("build", {}).get("toolchain"), boost=host.get("boost"),
                      clock_policy=clock_policy(host["frequencies"]) if "frequencies" in host else None)
    return dict(schema_version=1, status="INCONCLUSIVE" if failures else ("FAIL" if gate_failures else "PASS"),
                provenance=provenance,
                frequency_ratio=frequency_spread(arm["frequency_khz"] for arm in summaries),
                validity_failures=failures, gate_failures=gate_failures,
                expected_samples=len(expected), recorded_samples=len(records), arms=summaries,
                principal=principal)


def cpu_counters(cpus, proc=Path("/proc")):
    result = {}
    for line in (proc / "stat").read_text().splitlines():
        fields = line.split()
        if fields and fields[0].startswith("cpu") and fields[0][3:].isdigit():
            cpu = int(fields[0][3:])
            if cpu in cpus:
                result[cpu] = list(map(int, fields[1:]))
    if result.keys() != cpus or any(len(row) < 8 for row in result.values()):
        raise ValueError("cannot read complete protected CPU counters")
    return result


def cpu_busy_fraction(before, after):
    # guest fields already contribute to user/nice; count only the first eight.
    delta = [right - left for left, right in zip(before[:8], after[:8])]
    total = sum(delta)
    if total <= 0 or min(delta) < 0:
        raise ValueError("unavailable or nonmonotonic CPU counters")
    return (total - delta[3] - delta[4]) / total


def busy_seconds(counters, tick):
    """CPU time of each CPU so far, without idle and iowait."""
    return {cpu: sum(value for i, value in enumerate(row[:8]) if i not in (3, 4)) / tick
            for cpu, row in counters.items()}


def run_marker(tasks, protected):
    """Node processes and load of the protected CPUs at one end of the sampling."""
    return dict(monotonic=time.monotonic(), node_processes=node_processes(tasks),
                busy_seconds={str(cpu): value for cpu, value in
                              busy_seconds(cpu_counters(protected), os.sysconf("SC_CLK_TCK")).items()})


def node_process_usage(protocol, records, completion):
    """CPU time of every node process over the sampling, and the failures it causes.

    Linux does not record on which CPU a process spent its time. Its time on the
    protected CPUs is at most its whole CPU time, and at most the time that these
    CPUs were busy with anything but the worker. The smaller one is compared with
    `max_node_process_fraction` of a core.
    """
    start, end = protocol["host"]["run_start"], completion["run_end"]
    wall = finite(end["monotonic"] - start["monotonic"], "sampling time", positive=True)
    protected = {str(cpu) for cpu in protocol["host"]["protected_cpus"]}
    if set(start["busy_seconds"]) != protected or set(end["busy_seconds"]) != protected:
        raise ValueError("complete protected-CPU load at both ends of the sampling required")
    load = sum(finite(end["busy_seconds"][cpu] - start["busy_seconds"][cpu], "protected CPU load") for cpu in protected)
    workers = sum(record.get(key, 0.0) for record in records for key in ("user_seconds", "system_seconds"))
    other = max(0.0, load - workers)
    baseline = {(entry["pid"], entry["start_ticks"]): entry["cpu_seconds"] for entry in start["node_processes"]}
    latest = {}
    sightings = [start["node_processes"]]
    for record in records:
        sightings += [node_processes(record.get("affinity_audit_before", [])), record.get("node_processes", []),
                      node_processes(record.get("affinity_audit_after", []))]
    for entry in itertools.chain(*sightings, end["node_processes"]):
        finite(entry["cpu_seconds"], "node process CPU time")
        key = (entry["pid"], entry["start_ticks"])
        if key not in latest or entry["cpu_seconds"] >= latest[key]["cpu_seconds"]:
            latest[key] = entry
    budget = protocol["max_node_process_fraction"] * wall + 2 / protocol["host"]["clock_ticks_per_second"]
    usage, failures = [], []
    for key, entry in sorted(latest.items()):
        # A process that is not in the baseline counts with its whole CPU time.
        used = max(0.0, entry["cpu_seconds"] - baseline.get(key, 0.0))
        bound = min(used, other)
        usage.append({name: entry[name] for name in ("pid", "name", "executable", "affinity")}
                     | dict(run_cpu_seconds=used, protected_cpu_seconds_bound=bound))
        if bound > budget:
            failures.append(f"node process {entry['pid']} ({entry['name']}) used up to {bound:g} s on protected CPUs "
                            f"in {wall:g} s, more than {protocol['max_node_process_fraction']:.0%} of a core")
    return usage, failures


# Everything in a cpufreq snapshot except the current frequency is clock
# policy, which must not change during a run.
POLICY_KEYS = ("scaling_governor", "scaling_driver", "scaling_min_freq", "scaling_max_freq",
               "cpuinfo_max_freq", "boost")
# Host-wide turbo/boost switches (acpi-cpufreq/amd-pstate, intel_pstate); absent ones read as None.
BOOST_FILES = ("cpufreq/boost", "intel_pstate/no_turbo")


# Tells the worker that its standard input is the cycle counter.
CYCLE_COUNTER_VARIABLE = "T4A_BENCH_CYCLE_COUNTER"
LIBC = ctypes.CDLL(None, use_errno=True)
PERF_EVENT_OPEN = {"x86_64": 298, "aarch64": 241}
# Least share of an interval that the counter must have covered.
MIN_COUNTER_COVERAGE = 0.9


def open_cycle_counter():
    """File descriptor of a perf counter of the CPU cycles of this process and its later children.

    A read returns three native u64: cycles, and the nanoseconds the counter
    was enabled and running, which advance only while the process is on a CPU.
    Kernel cycles count too, because the kernel's time is part of the run time.
    The process reads the counter itself, so no other CPU interrupts it.
    """
    number = PERF_EVENT_OPEN.get(platform.machine())
    if platform.system() != "Linux" or number is None:
        raise ValueError(f"no CPU cycle counter on {platform.system()} {platform.machine()}")
    # struct perf_event_attr, PERF_ATTR_SIZE_VER0: PERF_TYPE_HARDWARE,
    # PERF_COUNT_HW_CPU_CYCLES, total time enabled and running, flag `inherit`.
    attributes = struct.pack("=IIQQQQQIIQ", 0, 64, 0, 0, 0, 1 | 2, 1 << 1, 0, 0, 0)
    descriptor = LIBC.syscall(ctypes.c_long(number), ctypes.create_string_buffer(attributes, 64), ctypes.c_int(0),
                              ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_ulong(0))
    if descriptor < 0:
        raise ValueError(f"cannot count CPU cycles ({os.strerror(ctypes.get_errno())}): hardware counters and "
                         "kernel.perf_event_paranoid <= 1 are required")
    return descriptor


def pin_and_count(cpu):
    """In a new child: run on `cpu` only, with the child's cycle counter as standard input."""
    os.sched_setaffinity(0, {cpu})
    descriptor = open_cycle_counter()
    os.dup2(descriptor, 0)
    if descriptor:
        os.close(descriptor)


def average_khz(used, seconds):
    """Average frequency over an interval of `seconds`, from the counter's increase over it."""
    values = [used.get(key) if isinstance(used, dict) else None for key in ("cycles", "enabled_ns", "running_ns")]
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("no CPU cycle count of the timed operation")
    cycles, enabled, running = values
    if running > enabled:
        raise ValueError("the cycle counter ran longer than it was enabled")
    if running < MIN_COUNTER_COVERAGE * max(enabled, seconds * 1e9):
        raise ValueError(f"the cycle counter covered only {running / 1e9:.3g} s of {seconds:.3g} s")
    khz = cycles / running * 1e6
    finite(khz, "average frequency", positive=True)
    return khz


def frequencies(cpus):
    result = {}
    for cpu in sorted(cpus):
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
        result[str(cpu)] = {}
        for key in ("scaling_cur_freq", *POLICY_KEYS):
            path = root / key
            result[str(cpu)][key] = path.read_text().strip() if path.exists() else None
    return result


def boost_state(root=Path("/sys/devices/system/cpu")):
    return {name: (root / name).read_text().strip() if (root / name).exists() else None for name in BOOST_FILES}


def clock_policy(snapshot):
    """Per-CPU clock policy of a `frequencies` snapshot: every key but the current frequency."""
    return {cpu: {key: value for key, value in fields.items() if key != "scaling_cur_freq"}
            for cpu, fields in snapshot.items()}


def frequency_values(snapshot, protected):
    expected = {str(cpu) for cpu in protected}
    if not isinstance(snapshot, dict) or set(snapshot) != expected:
        raise ValueError("complete protected-CPU frequency observations required")
    current = {}
    for cpu in sorted(expected):
        try:
            raw = snapshot[cpu]["scaling_cur_freq"]
            if isinstance(raw, bool):
                raise ValueError("boolean frequency")
            value = float(raw)
            finite(value, f"CPU {cpu} current frequency", positive=True)
            current[cpu] = value
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"positive numeric current frequency required for protected CPU {cpu}") from error
    return current


def busy_baseline(cpu, seconds, limit):
    """Frequency range of the measured CPU under load, frozen before the first sample."""
    span = frequency_under_load(cpu, seconds)
    drift = frequency_drift(cpu, *span, limit)
    if drift:
        raise ValueError(f"before sampling: {drift[0]}")
    return span


def frozen_frequency_bounds(host):
    """The run-wide frequency range, seeded with the busy baseline of the preflight."""
    span = host["busy_frequency_khz"]
    if not isinstance(span, list) or len(span) != 2:
        raise ValueError("busy frequency baseline must be [low, high]")
    for value in span:
        finite(value, "busy frequency baseline", positive=True)
    return {host["measured_cpu"]: (min(span), max(span))}


def frequency_drift(cpu, low, high, limit):
    if high / low > limit:
        return [f"frequency drift on measured CPU {cpu}: {low:g}–{high:g} kHz under load exceeds {limit:g}x"]
    return []


def host_noise_failures(record, protocol, frequency_bounds):
    """Host problems of one sample.

    `frequency_bounds` starts from the busy baseline and collects the average
    frequency of every timed operation, so `max_frequency_ratio` applies across
    all compared arms.
    """
    protected = set(protocol["host"]["protected_cpus"])
    cpu = protocol["host"]["measured_cpu"]
    tick = protocol["host"]["clock_ticks_per_second"]
    finite(tick, "CPU clock ticks per second", positive=True)
    allowance = 2 / tick
    failures = []
    idle = record["idle_busy_fraction"]
    busy = {int(key): value for key, value in record["protected_busy_seconds"].items()}
    if set(map(int, idle)) != protected or set(busy) != protected:
        raise ValueError("complete protected-CPU idle and busy observations required")
    for value in idle.values():
        finite(value, "idle busy fraction")
        if value > protocol["max_idle_busy_fraction"]:
            failures.append("protected CPU idle gate failed")
    for value in busy.values():
        finite(value, "protected CPU busy seconds")
    wall = record["process_seconds"]
    budget = protocol["max_external_busy_fraction"] * wall
    external = max(0.0, busy[cpu] - record["user_seconds"] - record["system_seconds"] - allowance)
    if abs(record["external_busy_seconds"] - external) > 1e-9:
        failures.append("measured CPU external activity accounting mismatch")
    if external > budget:
        failures.append("external activity on measured CPU")
    for sibling in protected - {cpu}:
        if busy[sibling] > allowance + budget:
            failures.append(f"SMT sibling {sibling} busy during sample")
    host = protocol["host"]
    frozen_policy = clock_policy(host["frequencies"])
    for endpoint in ("frequency_before", "frequency_after"):
        if clock_policy(record[endpoint]) != frozen_policy:
            failures.append(f"cpufreq policy (governor, driver, min/max, boost) changed at {endpoint}")
    for endpoint in ("boost_before", "boost_after"):
        if record[endpoint] != host["boost"]:
            failures.append(f"host boost/turbo state changed at {endpoint}: {record[endpoint]} vs {host['boost']}")
    limit = protocol["max_frequency_ratio"]
    finite(limit, "max_frequency_ratio", minimum=1.0)
    for endpoint in ("frequency_before", "frequency_after"):
        frequency_values(record[endpoint], protected)
    khz = average_khz(record["result"]["cpu_cycles"], record["result"]["seconds"])
    low, high = frequency_bounds[cpu]
    frequency_bounds[cpu] = (min(low, khz), max(high, khz))
    failures += frequency_drift(cpu, *frequency_bounds[cpu], limit)
    return failures


def check_proc_visibility(proc=Path("/proc")):
    for line in (proc / "mounts").read_text().splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[1] == "/proc":
            if fields[2] != "proc" or any(option.startswith("hidepid=") and option != "hidepid=0" for option in fields[3].split(",")):
                raise ValueError("host-visible /proc without hidepid is required")
            break
    else:
        raise ValueError("cannot verify /proc mount visibility")
    # Linux initial PID namespace inode (PROC_PID_INIT_INO). A nested PID
    # namespace cannot prove that other host userspace stays off measured CPUs.
    # https://github.com/torvalds/linux/blob/master/include/uapi/linux/nsfs.h
    if (proc / "self/ns/pid").stat().st_ino != 4026531836:
        raise ValueError("initial host PID namespace required; container-only audit is insufficient")


def tool_versions(**options):
    return {name: subprocess.check_output([name, "-Vv" if name == "rustc" else "-V"], text=True, **options).strip()
            for name in ("rustc", "cargo")}


def preflight(cpu, observers, toolchain=True, failures=None):
    """Confine the runner to the observers and record the host.

    `toolchain=False` is for runs without a build, on a host that may have no
    Rust. `failures` collects affinity violations instead of raising.
    """
    if platform.system() != "Linux" or not hasattr(os, "sched_setaffinity") or not hasattr(os, "wait4"):
        raise ValueError("Linux with sched affinity and wait4 is required")
    cpu_root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    protected = parse_cpu_set((cpu_root / "thread_siblings_list").read_text().strip())
    initial_affinity = os.sched_getaffinity(0)
    validate_cpus(platform.system(), cpu, observers, initial_affinity, protected)
    check_proc_visibility()
    os.sched_setaffinity(0, observers)
    if os.sched_getaffinity(0) != observers:
        raise ValueError("runner observer affinity could not be set")
    observations = audit_affinities(Path("/proc"), observers, protected, failures=failures)
    topology = {}
    for sibling in sorted(protected):
        root = Path(f"/sys/devices/system/cpu/cpu{sibling}/topology")
        topology[str(sibling)] = {key: (root / key).read_text().strip()
                                 for key in ("thread_siblings_list", "core_id", "physical_package_id")}
    frequency = frequencies(protected)
    frequency_values(frequency, protected)
    return dict(measured_cpu=cpu, observer_cpus=sorted(observers), protected_cpus=sorted(protected),
                clock_ticks_per_second=os.sysconf("SC_CLK_TCK"),
                initial_affinity=sorted(initial_affinity), runner_affinity=sorted(os.sched_getaffinity(0)),
                affinity_audit=observations, topology=topology, kernel=platform.uname()._asdict(),
                cpuinfo=PROC_CPUINFO.read_text(),
                proc_mounts=Path("/proc/mounts").read_text(),
                kernel_command_line=Path("/proc/cmdline").read_text(),
                frequencies=frequency, boost=boost_state(),
                runner_uid=os.getuid(), toolchain=tool_versions() if toolchain else None)


# Reads its own cycle counter (standard input) at the ends of 20 equal slices of a
# busy loop, and prints [increase of the three words, seconds] for each slice.
BUSY_LOOP = """
import json, os, struct, sys, time
def now():
    return struct.unpack("=3Q", os.read(0, 24)), time.monotonic()
slices, before = [], now()
for _ in range(20):
    end = before[1] + float(sys.argv[1]) / 20
    while time.monotonic() < end:
        pass
    after = now()
    slices.append([[b - a for a, b in zip(before[0], after[0])], after[1] - before[1]])
    before = after
print(json.dumps(slices))
"""


def frequency_under_load(cpu, seconds):
    """[lowest, highest] average kHz of `cpu` over the slices of a busy loop of `seconds`.

    The first slice is left out: the clock may still rise from idle.
    """
    os.close(open_cycle_counter())  # Reports a missing counter better than the child can.
    process = subprocess.run([sys.executable, "-I", "-c", BUSY_LOOP, str(seconds)], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, preexec_fn=lambda: pin_and_count(cpu),
                             timeout=10 * seconds + 30)
    if process.returncode:
        raise ValueError(f"busy loop on CPU {cpu} failed with exit {process.returncode}: {process.stderr[-300:]}")
    values = [average_khz(dict(zip(("cycles", "enabled_ns", "running_ns"), used)), length)
              for used, length in json.loads(process.stdout)[1:]]
    return [min(values), max(values)]


def audit_host(cpu, observers, protocol):
    """The host checks of a run, without a build or a sample: affinities, idle load, frequency and clock policy.

    The protected CPUs stay idle for `idle_seconds`. A busy loop then runs on
    the measured CPU for `prime_seconds`, to observe its frequency under load.
    """
    failures = []
    host = preflight(cpu, observers, toolchain=False, failures=failures)
    protected = set(host["protected_cpus"])
    before = cpu_counters(protected)
    time.sleep(protocol["idle_seconds"])
    after = cpu_counters(protected)
    idle = {str(core): cpu_busy_fraction(before[core], after[core]) for core in sorted(protected)}
    failures += [f"protected CPU {core} busy fraction {value:g} exceeds {protocol['max_idle_busy_fraction']:g} while idle"
                 for core, value in idle.items() if value > protocol["max_idle_busy_fraction"]]
    span = None
    try:
        span = frequency_under_load(cpu, protocol["prime_seconds"])
        failures += frequency_drift(cpu, *span, protocol["max_frequency_ratio"])
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        failures.append(f"no frequency of CPU {cpu} observed under load: {error}")
    if clock_policy(frequencies(protected)) != clock_policy(host["frequencies"]) or boost_state() != host["boost"]:
        failures.append("cpufreq policy or boost state changed during the audit")
    # Threads that appeared since the preflight; the earlier ones are already listed.
    seen = set(failures)
    late = []
    final = audit_affinities(Path("/proc"), observers, protected, failures=late)
    failures += [message for message in late if message not in seen]
    # CPU time during the audit. It is too short for the limit, which applies to a run.
    earlier = {(entry["pid"], entry["start_ticks"]): entry["cpu_seconds"] for entry in node_processes(host["affinity_audit"])}
    accepted = [entry | dict(audit_cpu_seconds=entry["cpu_seconds"] - earlier.get((entry["pid"], entry["start_ticks"]), 0.0))
                for entry in node_processes(final)]
    return dict(schema_version=2, status="AUDIT_FAILED" if failures else "AUDIT_OK", failures=failures, host=host,
                accepted_node_processes=accepted,
                idle_busy_fraction=idle, frequency_khz=span,
                completed_utc=datetime.now(timezone.utc).isoformat())


@contextmanager
def checkout_lock(repo):
    import fcntl
    lock = Path(git(repo, "rev-parse", "--git-path", "sum-benchmark.lock"))
    if not lock.is_absolute():
        lock = repo / lock
    with lock.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another summation experiment owns this checkout lock") from error
        yield


def build_environment(inherited, commit):
    blocked = {key for key, value in inherited.items() if value and (
        key.startswith("CARGO_PROFILE_") or (key.startswith("CARGO_TARGET_") and key != "CARGO_TARGET_DIR")
        or key in ("LD_PRELOAD", "LD_LIBRARY_PATH", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER",
                   "CARGO_BUILD_TARGET", "CARGO_BUILD_RUSTC", "CARGO_BUILD_RUSTC_WRAPPER",
                   "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_RUSTFLAGS"))}
    if blocked:
        raise ValueError(f"unsupported inherited build/profile overrides: {sorted(blocked)}")
    env = inherited | dict.fromkeys(THREADS, "1") | {"T4A_BENCH_GIT_COMMIT": commit}
    # Registry credentials remain available to Cargo, but never enter evidence.
    safe = (*THREADS, "T4A_BENCH_GIT_COMMIT", "CARGO_TARGET_DIR", "CARGO_BUILD_JOBS", "CARGO_INCREMENTAL",
            "RUSTUP_TOOLCHAIN", "CARGO_HOME", "RUSTUP_HOME")
    recorded = {key: env[key] for key in safe if key in env}
    # C/C++ toolchain inputs a build script (the cc crate) reads, including the
    # per-target forms such as CC_x86_64_unknown_linux_gnu and TARGET_CFLAGS.
    compiler = ("CC", "CXX", "AR", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "ARFLAGS", "CRATE_CC_NO_DEFAULTS")
    recorded |= {key: value for key, value in env.items()
                 if key in compiler or any(key.startswith(base + "_") or key == "TARGET_" + base or key == "HOST_" + base
                                           for base in compiler)}
    return env, recorded


def valid_cpu_backend(value):
    return (isinstance(value, dict) and set(value) == {"package_id", "features"}
            and isinstance(value["package_id"], str) and value["package_id"]
            and isinstance(value["features"], list) and all(isinstance(f, str) for f in value["features"]))


def parse_build_output(lines):
    """Worker binary, profile and features, plus the resolved CPU backend, from Cargo JSON."""
    binaries = set()
    cargo_profile = features = None
    backends = []
    for line in lines:
        event = json.loads(line)
        if event.get("reason") != "compiler-artifact":
            continue
        target = event.get("target", {})
        if target.get("name") == "sum_benchmark" and "example" in target.get("kind", []) and event.get("executable"):
            cargo_profile = event.get("profile", {})
            if (cargo_profile.get("debug_assertions") is not False or cargo_profile.get("opt_level") != "3"
                    or cargo_profile.get("overflow_checks") is not False):
                raise ValueError("Cargo profile is not the default optimized release profile")
            features = sorted(event.get("features", []))
            binaries.add(Path(event["executable"]).resolve())
        elif target.get("name") == CPU_BACKEND_TARGET and "lib" in target.get("kind", []):
            backends.append(dict(package_id=event.get("package_id"), features=sorted(event.get("features", []))))
    if len(binaries) != 1:
        raise ValueError("Cargo must identify exactly one sum_benchmark executable")
    if "fourier" not in features:
        raise ValueError("sum_benchmark was built without the fourier feature")
    if len(backends) != 1 or not valid_cpu_backend(backends[0]):
        raise ValueError(f"Cargo must report exactly one {CPU_BACKEND_TARGET} library artifact")
    return binaries.pop(), cargo_profile, features, backends[0]


def build_worker(repo, output, target_cpu=None, build_only=False):
    """Build the worker once. `build_only` leaves a directory that `load_prebuilt` accepts."""
    source = clean_checkout(repo) | {"cargo_config_sha256": cargo_config_snapshot(repo)}
    env, recorded_environment = build_environment(dict(os.environ), source["commit"])
    if target_cpu is not None:
        # An explicit target keeps the flags off build scripts and proc macros,
        # which run on this machine and not on the benchmark host.
        flags = {"RUSTFLAGS": f"-C target-cpu={target_cpu}", "CARGO_BUILD_TARGET": f"{platform.machine()}-unknown-linux-gnu"}
        env |= flags
        recorded_environment |= flags
    with (output / "build.stdout").open("x") as stdout, (output / "build.stderr").open("x") as stderr:
        process = subprocess.run(BUILD_COMMAND, cwd=repo, env=env, stdout=stdout, stderr=stderr, check=False)
    if process.returncode:
        raise ValueError(f"release build failed ({process.returncode}); see build.stderr")
    binary, cargo_profile, features, cpu_backend = parse_build_output(
        (output / "build.stdout").read_text().splitlines())
    if clean_checkout(repo) | {"cargo_config_sha256": cargo_config_snapshot(repo)} != source:
        raise ValueError("checkout or Cargo configuration changed during release build")
    toolchain = tool_versions(cwd=repo, env=env)
    if build_only:
        binary = Path(shutil.copy2(binary, output / PREBUILT_FILES[0]))
    build = source | dict(profile="release", cpu_backend=cpu_backend, toolchain=toolchain,
                          features=features, build_command=BUILD_COMMAND,
                          binary_sha256=digest(binary),
                          environment=recorded_environment, cargo_profile=cargo_profile,
                          build_stdout_sha256=digest(output / "build.stdout"),
                          build_stderr_sha256=digest(output / "build.stderr"))
    if build_only:
        cfg = subprocess.check_output(["rustc", "--print", "cfg", "-C", f"target-cpu={target_cpu or 'generic'}"],
                                      cwd=repo, env=env, text=True)
        build |= dict(build_only=True, machine=platform.machine(), target_cpu=target_cpu,
                      target_features=sorted(line.split('"')[1] for line in cfg.splitlines()
                                             if line.startswith('target_feature="')))
    manifest = output / "build.json"
    write_json(manifest, build)
    return binary, manifest


def missing_cpu_features(features, cpuinfo):
    """rustc x86-64 target features that some CPU in `/proc/cpuinfo` lacks; unknown names count as missing."""
    flags = [set(line.split(":", 1)[1].split()) for line in cpuinfo.splitlines()
             if line.split(":", 1)[0].strip() == "flags"]
    if not flags:
        raise ValueError("cannot read CPU flags from /proc/cpuinfo")
    available = set.intersection(*flags)
    return [name for name in features if CPUINFO_FLAGS.get(name, name.replace(".", "_")) not in available]


def load_prebuilt(repo, directory, output):
    """Copy a --build-only directory into the evidence and check it against this checkout and host."""
    for name in PREBUILT_FILES:
        if not (directory / name).is_file():
            raise ValueError(f"not a --build-only directory, missing {name}: {directory}")
        shutil.copyfile(directory / name, output / name)
    binary, manifest = output / PREBUILT_FILES[0], output / "build.json"
    binary.chmod(0o755)  # The transfer may drop the mode; the content is hashed below.
    build = json.loads(manifest.read_text())
    if build.get("build_only") is not True:
        raise ValueError("--prebuilt needs a directory written by --build-only")
    verify_saved_build(dict(provenance=provenance(repo, binary, manifest)), build)
    for stream in ("stdout", "stderr"):
        if build["build_" + stream + "_sha256"] != digest(output / ("build." + stream)):
            raise ValueError(f"prebuilt build.{stream} differs from its build record")
    if build["machine"] != platform.machine():
        raise ValueError(f"prebuilt for {build['machine']}, this host is {platform.machine()}")
    if build["machine"] == "x86_64":
        missing = missing_cpu_features(build["target_features"], PROC_CPUINFO.read_text())
        if missing:
            raise ValueError(f"prebuilt for target CPU {build['target_cpu']}, this host lacks {missing}")
    return binary, manifest


def run_process(command, stem, env, timeout, before_exec=None, monitor=None, cwd=None):
    """Retain raw streams and reap exactly this PID with wait4 (Linux KiB RSS)."""
    failures, timed_out, status, usage = [], False, None, None
    started = time.monotonic()
    with Path(str(stem) + ".stdout").open("xb") as stdout, Path(str(stem) + ".stderr").open("xb") as stderr:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                   start_new_session=True, preexec_fn=before_exec)
        try:
            while True:
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    break
                if time.monotonic() - started > timeout:
                    timed_out = True
                    failures.append(f"worker timeout after {timeout}s")
                    os.killpg(process.pid, signal.SIGKILL)
                    _, status, usage = os.wait4(process.pid, 0)
                    break
                if monitor is not None:
                    try:
                        monitor(process.pid)
                    except (ValueError, OSError) as error:
                        # The sample is invalid, but the worker finishes and its evidence is kept.
                        failures.append(str(error))
                        monitor = None
                time.sleep(0.05)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status, usage = os.wait4(process.pid, 0)
            raise
        finally:
            if status is not None:
                process.returncode = os.waitstatus_to_exitcode(status)
    # Darwin reports bytes; the helper is unit-tested there, but measurement
    # preflight still requires Linux, whose ru_maxrss is KiB.
    peak = usage.ru_maxrss / (1024 if platform.system() == "Darwin" else 1)
    return dict(pid=process.pid, exit_code=process.returncode, peak_rss_kib=peak,
                user_seconds=usage.ru_utime, system_seconds=usage.ru_stime,
                process_seconds=time.monotonic() - started, timed_out=timed_out,
                validity_failures=failures)


def observe(binary, config, repetition, index, output, protocol, repo, manifest, frequency_bounds):
    cpu = protocol["host"]["measured_cpu"]
    protected = set(protocol["host"]["protected_cpus"])
    observers = set(protocol["host"]["observer_cpus"])
    record = dict(index=index, repetition=repetition, config=config, validity_failures=[])
    stem = output / "raw" / f"{index:04d}"
    check_immutable(repo, binary, manifest, protocol["provenance"])
    idle_before = cpu_counters(protected)
    audit_before = audit_affinities(Path("/proc"), observers, protected)
    time.sleep(protocol["idle_seconds"])
    idle_after = cpu_counters(protected)
    idle_busy = {str(key): cpu_busy_fraction(idle_before[key], idle_after[key]) for key in protected}
    record["idle_busy_fraction"] = idle_busy
    record["affinity_audit_before"] = audit_before
    record["started_utc"] = datetime.now(timezone.utc).isoformat()
    record["boost_before"] = boost_state()
    record["frequency_before"] = frequencies(protected)
    frequency_values(record["frequency_before"], protected)
    if any(value > protocol["max_idle_busy_fraction"] for value in idle_busy.values()):
        record["error"] = "protected CPU idle gate failed before launch"
        return record
    counters_before = cpu_counters(protected)
    worker_audits = []
    nodes = {}

    def monitor(pid):
        tasks = audit_affinities(Path("/proc"), observers, protected, worker_pid=pid, worker_cpu=cpu)
        # Audit every task at every poll; repeated full snapshots need not be retained.
        worker_audits.append(compact_affinity_audit(tasks, pid, cpu, protected))
        nodes.update({(entry["pid"], entry["start_ticks"]): entry for entry in node_processes(tasks)})

    record.update(run_process([str(binary), canonical(config)], stem,
                             os.environ | protocol["thread_env"] | {CYCLE_COUNTER_VARIABLE: "stdin"},
                             protocol["timeout_seconds"],
                             before_exec=lambda: pin_and_count(cpu), monitor=monitor, cwd=repo))
    record["stdout_sha256"] = digest(Path(str(stem) + ".stdout"))
    record["stderr_sha256"] = digest(Path(str(stem) + ".stderr"))
    try:
        record["runtime_affinity_audits"] = worker_audits
        record["node_processes"] = [nodes[key] for key in sorted(nodes)]
        record["affinity_audit_after"] = audit_affinities(Path("/proc"), observers, protected)
        record["frequency_after"] = frequencies(protected)
        record["boost_after"] = boost_state()
        counters_after = cpu_counters(protected)
        tick = protocol["host"]["clock_ticks_per_second"]
        before, after = busy_seconds(counters_before, tick), busy_seconds(counters_after, tick)
        busy = {key: after[key] - before[key] for key in protected}
        child_cpu = record["user_seconds"] + record["system_seconds"]
        external = max(0.0, busy[cpu] - child_cpu - 2 / tick)
        record["protected_busy_seconds"] = busy
        record["external_busy_seconds"] = external
        if record["exit_code"]:
            record["error"] = f"worker exit {record['exit_code']} (raw stderr retained)"
        else:
            try:
                record["result"] = validate_result(Path(str(stem) + ".stdout").read_text(), config, protocol["provenance"]["commit"])
            except (ValueError, UnicodeError) as error:
                record["error"] = str(error)
        if "error" not in record:
            try:
                record["validity_failures"].extend(host_noise_failures(record, protocol, frequency_bounds))
            except ValueError as error:
                record["validity_failures"].append(str(error))
        check_immutable(repo, binary, manifest, protocol["provenance"])
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        # The sample is invalid, but what the worker left behind stays on record.
        record.setdefault("error", str(error))
        record["validity_failures"].append(str(error))
    return record


def verify_saved_host(protocol, records, completion):
    host = protocol["host"]
    cpu = host["measured_cpu"]
    protected, observers = set(host["protected_cpus"]), set(host["observer_cpus"])
    validate_cpus(host["kernel"]["system"], cpu, observers, set(host["initial_affinity"]), protected)
    if set(host["runner_affinity"]) != observers:
        raise ValueError("missing runner observer affinity proof")

    # Root identifies the node's processes only if the runner is an ordinary user.
    ordinary_runner = bool(host.get("runner_uid"))

    def audit(tasks, worker_pid=None):
        if not tasks:
            raise ValueError("missing host affinity audit")
        found = False
        for task in tasks:
            affinity = set(task["affinity"])
            if task["pid"] == worker_pid:
                found = True
                if affinity != {cpu}:
                    raise ValueError("saved worker thread affinity changed")
            elif affinity & protected and not (ordinary_runner and "node_process" in task):
                raise ValueError("saved userspace thread overlaps protected CPUs")
        return found

    audit(host["affinity_audit"])
    audit(completion["final_affinity_audit"])
    frequency_bounds = frozen_frequency_bounds(host)
    for record in records:
        if record.get("error"):
            continue
        for key in ("peak_rss_kib", "process_seconds"):
            finite(record[key], key, positive=True)
        for key in ("user_seconds", "system_seconds", "external_busy_seconds"):
            finite(record[key], key)
        datetime.fromisoformat(record["started_utc"])
        if record["timed_out"] or record["process_seconds"] < protocol["prime_seconds"]:
            raise ValueError("missing full per-child priming or terminated child")
        noise = host_noise_failures(record, protocol, frequency_bounds)
        if noise:
            raise ValueError(f"saved host noise gate failed: {noise}")
        audit(record["affinity_audit_before"])
        audit(record["affinity_audit_after"])
        observed, previous = False, -1.0
        for item in record["runtime_affinity_audits"]:
            finite(item["monotonic"], "runtime affinity timestamp")
            checksum = item["tasks_sha256"]
            if (not isinstance(checksum, str) or len(checksum) != 64
                    or any(char not in "0123456789abcdef" for char in checksum)):
                raise ValueError("invalid compact affinity snapshot digest")
            count, workers = item["task_count"], item["worker_thread_count"]
            if (type(count) is not int or type(workers) is not int or count < 1 or not 0 <= workers <= count
                    or item["other_protected_thread_count"] != 0 or item["monotonic"] < previous
                    or item["worker_cpus"] != ([cpu] if workers else [])):
                raise ValueError("invalid compact runtime affinity proof")
            previous = item["monotonic"]
            observed |= workers > 0
        if not observed:
            raise ValueError("missing measured worker thread affinity audit")


def verify_saved_build(protocol, build):
    provenance = protocol["provenance"]
    for key in ("commit", "source_sha256", "cargo_lock_sha256", "binary_sha256"):
        size = 40 if key == "commit" else 64
        value = provenance[key]
        if (not isinstance(value, str) or len(value) != size or any(c not in "0123456789abcdef" for c in value)
                or build[key] != value):
            raise ValueError(f"missing or inconsistent saved build provenance: {key}")
    configs = provenance["cargo_config_sha256"]
    if not isinstance(configs, dict) or not configs or configs != build["cargo_config_sha256"]:
        raise ValueError("missing or inconsistent saved Cargo configuration hashes")
    if (build["profile"] != "release" or not valid_cpu_backend(build.get("cpu_backend"))
            or not isinstance(build["features"], list) or "fourier" not in build["features"]
            or build["build_command"] != BUILD_COMMAND
            or build["cargo_profile"]["opt_level"] != "3"
            or build["cargo_profile"]["debug_assertions"] is not False
            or build["cargo_profile"]["overflow_checks"] is not False):
        raise ValueError("saved build is not the declared default optimized release")


def analyze_saved(output):
    protocol = json.loads((output / "protocol.json").read_text())
    records = []
    failures = []
    nodes = None
    with (output / "samples.jsonl").open() as handle:
        for number, line in enumerate(handle, 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                failures.append(f"malformed/truncated sample line {number}")
    try:
        completion = json.loads((output / "completion.json").read_text())
        failures.extend(completion["validity_failures"])
        if not completion.get("final_affinity_audit"):
            failures.append("missing final host affinity audit")
        if not completion["complete"] or completion["final_provenance"] != protocol["provenance"]:
            failures.append("incomplete run or missing immutable final provenance")
        for key, path in (("protocol_sha256", output / "protocol.json"), ("samples_sha256", output / "samples.jsonl")):
            if completion[key] != digest(path):
                failures.append(f"changed saved evidence: {path.name}")
        if protocol["provenance"]["build_sha256"] != digest(output / "build.json"):
            failures.append("changed/missing saved build provenance")
        verify_saved_build(protocol, json.loads((output / "build.json").read_text()))
        nodes, excessive = node_process_usage(protocol, records, completion)
        failures.extend(excessive)
        verify_saved_host(protocol, records, completion)
        for record in records:
            if record.get("error") and "exit_code" not in record:
                continue  # Failed before the worker ran: there are no raw streams.
            for stream in ("stdout", "stderr"):
                path = output / "raw" / f"{record['index']:04d}.{stream}"
                if record.get(stream + "_sha256") != digest(path):
                    failures.append(f"changed raw evidence: {path.name}")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        failures.append(f"completion/evidence verification failed: {error}")
    protocol["validity_failures"] = protocol.get("validity_failures", []) + failures
    return analyze(protocol, records) | dict(node_processes=nodes)


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--output", type=Path, help="new output directory; never overwritten")
    result.add_argument("--cpu", type=int, help="single measured logical CPU")
    result.add_argument("--observer-cpus", help="observer CPU list/ranges, e.g. 0-1,4-7")
    result.add_argument("--analyze", type=Path, metavar="DIR", help="regenerate summary from saved immutable evidence")
    result.add_argument("--build-only", action="store_true",
                        help="build the worker into --output for a later --prebuilt run on another host")
    result.add_argument("--target-cpu", help="with --build-only: rustc target-cpu of the benchmark host, e.g. znver4")
    result.add_argument("--prebuilt", type=Path, metavar="DIR", help="measure the --build-only binary in DIR; never calls Cargo")
    result.add_argument("--audit-only", action="store_true",
                        help="host checks only (processes, affinities, idle load, frequency); no build, no samples")
    result.add_argument("--prepare-only", action="store_true", help="build/freeze/preflight only; no timed samples")
    result.add_argument("--smoke", action="store_true", help="small plumbing grid; can never PASS the full gate")
    result.add_argument("--repetitions", type=int, default=5)
    for name, default in (("prime-seconds", 2.0), ("relative-error-limit", 1e-8),
                          ("maxabs-error-limit", 1e-8), ("time-ratio-limit", 0.8),
                          ("cancellation-fraction-min", 0.1), ("max-relative-mad", 0.20),
                          ("max-idle-busy-fraction", 0.02), ("max-external-busy-fraction", 0.02),
                          ("idle-seconds", 0.5), ("timeout-seconds", 900.0)):
        result.add_argument("--" + name, type=float, default=default)
    result.add_argument("--max-frequency-ratio", type=float, default=None,
                        help="highest/lowest measured-CPU frequency under load over the run; default and ceiling: "
                             "time-ratio-limit ** -0.5")
    return result


def check_modes(args):
    """Reject option combinations that would silently ignore one of them."""
    exclusive = [name for name in ("analyze", "build_only", "audit_only") if getattr(args, name)]
    others = [name for name in ("prebuilt", "prepare_only", "smoke") if getattr(args, name)]
    if len(exclusive) > 1 or (exclusive and others):
        raise ValueError(f"options cannot be combined: {exclusive + others}")
    if args.target_cpu is not None:
        if not args.build_only:
            raise ValueError("--target-cpu needs --build-only")
        if args.target_cpu == "native" or not args.target_cpu.replace("-", "").replace("_", "").replace(".", "").isalnum():
            raise ValueError("--target-cpu must name the benchmark host's CPU; native would mean the build machine")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        check_modes(args)
    except ValueError as error:
        print(f"INCONCLUSIVE: {error}", file=sys.stderr)
        return 2
    if args.analyze:
        try:
            summary = analyze_saved(args.analyze.resolve())
            write_json(args.analyze / "summary.json", summary, mode="w")
            print(summary["status"])
            return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[summary["status"]]
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"INCONCLUSIVE: cannot analyze saved run: {error}", file=sys.stderr)
            return 2
    output = None
    created_output = False
    protocol = None
    records = []
    try:
        if platform.system() != "Linux":
            raise ValueError("Linux is required for measurement; --analyze works on other platforms")
        build_environment(dict(os.environ), "unrecorded")
        if args.output is None or (not args.build_only and (args.cpu is None or args.observer_cpus is None)):
            raise ValueError("--output is required, and --cpu and --observer-cpus for everything but --build-only")
        if args.repetitions < 1:
            raise ValueError("positive repetitions required")
        limits = {key: value for key, value in vars(args).items() if isinstance(value, float)}
        for key, value in limits.items():
            finite(value, key, positive=True)
        if args.max_frequency_ratio is None:
            args.max_frequency_ratio = frequency_ratio_ceiling(args.time_ratio_limit)
            limits["max_frequency_ratio"] = args.max_frequency_ratio
        if not 1 <= args.max_frequency_ratio <= frequency_ratio_ceiling(args.time_ratio_limit):
            raise ValueError("--max-frequency-ratio must lie in [1, time-ratio-limit ** -0.5]")
        if any(value > 1 for key, value in limits.items() if key.endswith("fraction") or key == "cancellation_fraction_min"):
            raise ValueError("invalid frequency or fractional bound")
        observers = None if args.build_only else parse_cpu_set(args.observer_cpus)
        repo = Path(__file__).resolve().parent.parent
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()  # Exclusive creation preserves earlier evidence.
        created_output = True
        if args.build_only:
            with checkout_lock(repo):
                build_worker(repo, output, target_cpu=args.target_cpu, build_only=True)
            print("BUILT")
            return 0
        protocol = make_protocol(args.repetitions, args.prime_seconds, args.smoke, **{key: value for key, value in limits.items() if key != "prime_seconds"})
        if args.audit_only:
            audit = audit_host(args.cpu, observers, protocol)
            write_json(output / "audit.json", audit)
            for entry in audit["accepted_node_processes"]:
                print(f"accepted: node process {entry['pid']} ({entry['name']}) on CPUs {entry['affinity']}, "
                      f"{entry['audit_cpu_seconds']:g} s CPU time during the audit")
            print("\n".join([*audit["failures"], audit["status"]]))
            return 2 if audit["failures"] else 0
        (output / "raw").mkdir()
        with checkout_lock(repo):
            if args.prebuilt:
                # Before the preflight: a wrong binary should not cost a host audit.
                binary, manifest = load_prebuilt(repo, args.prebuilt.resolve(), output)
                host = preflight(args.cpu, observers, toolchain=False)
            else:
                host = preflight(args.cpu, observers)
                binary, manifest = build_worker(repo, output)
            host["busy_frequency_khz"] = busy_baseline(args.cpu, protocol["prime_seconds"], protocol["max_frequency_ratio"])
            protected = set(host["protected_cpus"])
            host["run_start"] = run_marker(audit_affinities(Path("/proc"), observers, protected), protected)
            protocol.update(prepare_only=args.prepare_only, host=host,
                            started_utc=datetime.now(timezone.utc).isoformat(),
                            provenance=provenance(repo, binary, manifest))
            write_json(output / "protocol.json", protocol)
            frozen_protocol_hash = digest(output / "protocol.json")
            frequency_bounds = frozen_frequency_bounds(host)
            with (output / "samples.jsonl").open("x") as samples:
                if not args.prepare_only:
                    total = len(list(schedule(protocol)))
                    for index, (repetition, config) in enumerate(schedule(protocol)):
                        if digest(output / "protocol.json") != frozen_protocol_hash:
                            raise ValueError("frozen protocol changed during measurement")
                        try:
                            record = observe(binary, config, repetition, index, output, protocol, repo, manifest,
                                             frequency_bounds)
                        except (OSError, ValueError, subprocess.SubprocessError) as error:
                            record = dict(index=index, repetition=repetition, config=config, error=str(error), validity_failures=[str(error)])
                        records.append(record)
                        samples.write(canonical(record) + "\n")
                        samples.flush()
                        os.fsync(samples.fileno())
                        print(f"{index + 1}/{total} {config['family']} {config['method']} {'invalid' if record.get('error') or record['validity_failures'] else 'recorded'}", flush=True)
                        if record.get("error") or record["validity_failures"]:
                            break  # No selective retries; the missing remainder is inconclusive.
            check_immutable(repo, binary, manifest, protocol["provenance"])
            if digest(output / "protocol.json") != frozen_protocol_hash:
                raise ValueError("frozen protocol changed during measurement")
            final_audit = audit_affinities(Path("/proc"), observers, protected)
            run_end = run_marker(final_audit, protected)
            write_json(output / "completion.json", dict(complete=not args.prepare_only and len(records) == len(list(schedule(protocol))),
                final_provenance=provenance(repo, binary, manifest), final_affinity_audit=final_audit, run_end=run_end,
                validity_failures=[], protocol_sha256=digest(output / "protocol.json"),
                samples_sha256=digest(output / "samples.jsonl"), completed_utc=datetime.now(timezone.utc).isoformat()))
            summary = analyze_saved(output)
            write_json(output / "summary.json", summary)
            print(summary["status"])
            return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[summary["status"]]
    except (OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        failure = dict(status="INCONCLUSIVE", error=str(error) or "interrupted",
                       recorded_samples=len(records), completed_utc=datetime.now(timezone.utc).isoformat())
        if created_output and not (output / "summary.json").exists():
            write_json(output / "failure.json", failure)
            write_json(output / "summary.json", failure)
        print(f"INCONCLUSIVE: {failure['error']}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
