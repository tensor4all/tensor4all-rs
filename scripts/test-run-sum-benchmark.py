#!/usr/bin/env python3
"""Focused regression tests for the fail-closed Linux summation harness."""
import copy
import importlib.util
import json
import os
import shutil
import struct
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("run-sum-benchmark.py")
SPEC = importlib.util.spec_from_file_location("sum_runner", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def cycle_count(seconds, khz=2000000.0):
    """The counter's increase over an operation of `seconds` at an average of `khz`."""
    nanoseconds = round(seconds * 1e9)
    return dict(cycles=round(khz * nanoseconds / 1e6), enabled_ns=nanoseconds, running_ns=nanoseconds)


def scale_seconds(record, factor):
    result = record["result"]
    result["seconds"] *= factor
    result["cpu_cycles"] = cycle_count(result["seconds"])


def worker_result(config, seconds=1.0, error=1e-12):
    checksum = dict(sum_re=1.0, sum_im=0.0, sum_sq=1.0, maxabs=1.0,
                    weighted_re=1.0, weighted_im=0.0)
    return dict(schema_version=1, config=config, build_commit="a" * 40,
                release=True, scalar="c64", sites=config["size"] + 3 if
                config["family"] == "fourier" else config["size"], terms=config["terms"],
                seconds=seconds, cpu_cycles=cycle_count(seconds), max_bond_dim=4, relative_error=error,
                maxabs_relative_error=error, maxabs_error=error,
                cancellation_fraction=0.5, cancellation_maxabs_relative_error=error,
                discarded_weight=0.0 if config["method"] == "density" else None,
                aci={} if config["method"] == "aci" else None,
                reference=checksum, checksum=checksum.copy(),
                thread_env={key: "1" for key in MODULE.THREADS})


POLICY = dict(scaling_governor="performance", scaling_driver="acpi-cpufreq", scaling_min_freq="2000000",
              scaling_max_freq="2000000", cpuinfo_max_freq="3500000", boost=None)
BOOST = {"cpufreq/boost": "0", "intel_pstate/no_turbo": None}


def snapshot(khz="2000000", cpus=(2, 3)):
    return {str(cpu): {"scaling_cur_freq": khz} | POLICY for cpu in cpus}


def report_fixture(smoke=False):
    protocol = MODULE.make_protocol(repetitions=5, prime_seconds=2.0, smoke=smoke)
    protocol["provenance"] = {"commit": "a" * 40}
    records = []
    for repetition, config in MODULE.schedule(protocol):
        seconds = 0.5 if config["method"] == "aci" else 1.0
        records.append(dict(repetition=repetition, config=config,
                            result=worker_result(config, seconds), validity_failures=[],
                            peak_rss_kib=1024, exit_code=0))
    return protocol, records


class ProtocolTests(unittest.TestCase):
    def test_frozen_grid_and_alternation(self):
        protocol = MODULE.make_protocol()
        self.assertEqual(len(protocol["cases"]), 17)
        self.assertEqual(len(list(MODULE.schedule(protocol))), 935)
        self.assertEqual({(c["family"], c["size"], c["input_seed"]) for c in
                          protocol["cases"] if c["family"] == "fourier"},
                         {("fourier", 4, 0), ("fourier", 5, 0),
                          ("fourier", 6, 0), ("fourier", 6, 1), ("fourier", 6, 2)})
        rows = list(MODULE.schedule(protocol))
        first = [c["method"] for r, c in rows if r == 0][:11]
        second = [c["method"] for r, c in rows if r == 1][:11]
        self.assertEqual(second, list(reversed(first)))

    def test_cpu_constraints_and_smt_safety(self):
        for system, measured, observers, allowed, siblings in [
            ("Darwin", 2, {0}, {0, 2}, {2}),
            ("Linux", 2, {2}, {0, 2}, {2}),
            ("Linux", 2, set(), {0, 2}, {2}),
            ("Linux", 2, {0}, {0}, {2}),
            ("Linux", 2, {0}, {0, 2}, {0, 2}),
        ]:
            with self.subTest(system=system, observers=observers):
                with self.assertRaises(ValueError):
                    MODULE.validate_cpus(system, measured, observers, allowed, siblings)
        MODULE.validate_cpus("Linux", 2, {0, 1}, {0, 1, 2, 3}, {2, 3})
        self.assertEqual(MODULE.parse_cpu_set("0-2,5"), {0, 1, 2, 5})
        for bad in ("", "2-1", "-1", "x"):
            with self.assertRaises(ValueError):
                MODULE.parse_cpu_set(bad)

    def test_proc_audit_checks_all_threads_and_worker_affinity(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            for pid, cpus in ((100, "0-1"), (101, "2")):
                folder = proc / str(pid)
                (folder / "task" / str(pid)).mkdir(parents=True)
                (folder / "cmdline").write_bytes(b"agent\0")
                (folder / "task" / str(pid) / "status").write_text(
                    f"Name:\tagent\nCpus_allowed_list:\t{cpus}\n")
            self.assertEqual(len(MODULE.audit_affinities(proc, {0, 1}, {2}, 101)), 2)
            with self.assertRaises(ValueError):
                MODULE.audit_affinities(proc, {0, 1}, {2})
            thread = proc / "100/task/102"
            thread.mkdir()
            (thread / "status").write_text("Cpus_allowed_list:\t0-2\n")
            with self.assertRaises(ValueError):
                MODULE.audit_affinities(proc, {0, 1}, {2}, 101)

    def test_proc_audit_skips_thread_that_exits_after_listing(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            folder = proc / "100"
            for tid in (100, 101):
                (folder / "task" / str(tid)).mkdir(parents=True)
                (folder / "task" / str(tid) / "status").write_text("Cpus_allowed_list:\t0-1\n")
            (folder / "cmdline").write_bytes(b"daemon\0")
            real = MODULE.status_affinity

            def exits(error, remove=True):
                def read(path):
                    if path.parent.name == "101":
                        if remove:
                            shutil.rmtree(path.parent)
                        raise error
                    return real(path)
                return read

            for error in (FileNotFoundError(), ProcessLookupError()):
                with patch.object(MODULE, "status_affinity", exits(error)):
                    tasks = MODULE.audit_affinities(proc, {0, 1}, {2})
                self.assertEqual([task["tid"] for task in tasks], [100])
                (folder / "task/101").mkdir()
                (folder / "task/101/status").write_text("Cpus_allowed_list:\t0-1\n")
            # A status read that fails while the thread still exists is an audit failure.
            with patch.object(MODULE, "status_affinity", exits(FileNotFoundError(), remove=False)):
                with self.assertRaises(ValueError):
                    MODULE.audit_affinities(proc, {0, 1}, {2})

    def test_proc_audit_does_not_mistake_empty_userspace_for_kernel(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            folder = proc / "100"
            task = folder / "task/100"
            task.mkdir(parents=True)
            (folder / "cmdline").write_bytes(b"")
            (folder / "stat").write_text("100 (empty argv) S 1 1 1 0 0 0 0\n")
            (task / "status").write_text("Cpus_allowed_list:\t0-2\n")
            allowed = proc / "101/task/101"
            allowed.mkdir(parents=True)
            (proc / "101/cmdline").write_bytes(b"observer\0")
            (allowed / "status").write_text("Cpus_allowed_list:\t0-1\n")
            with self.assertRaises(ValueError):
                MODULE.audit_affinities(proc, {0, 1}, {2})

    def test_node_processes_are_accepted_by_their_real_user_and_marked(self):
        def audit(uid="0", runner=1000, cpus="0-2"):
            with tempfile.TemporaryDirectory() as directory, patch.object(MODULE.os, "getuid", return_value=runner):
                folder = Path(directory) / "100"
                for tid in (100, 101):
                    (folder / "task" / str(tid)).mkdir(parents=True)
                    (folder / "task" / str(tid) / "status").write_text(
                        f"Name:\tx\nUid:\t{uid}\t0\t0\t0\nCpus_allowed_list:\t{cpus}\n")
                (folder / "cmdline").write_bytes(b"slurmstepd: [77.batch]\0")
                # Fields 14, 15 and 22 of /proc/<pid>/stat: user, system and start time.
                (folder / "stat").write_text("100 (a (b) c) S 1 1 1 0 0 0 0 0 0 0 250 50 0 0 20 0 1 0 4321 0 0\n")
                failures = []
                return MODULE.audit_affinities(Path(directory), {0, 1}, {2}, failures=failures), failures

        tasks, failures = audit()
        self.assertEqual(failures, [])
        ticks = os.sysconf("SC_CLK_TCK")
        usage = dict(name="a (b) c", start_ticks=4321, cpu_seconds=300 / ticks)
        self.assertEqual([task["node_process"] for task in tasks], [usage, usage])
        self.assertEqual(MODULE.node_processes(tasks),
                         [usage | dict(pid=100, executable="slurmstepd: [77.batch]", affinity=[0, 1, 2])])
        compact = MODULE.compact_affinity_audit(tasks, 999, 2, {2})
        self.assertEqual((compact["node_protected_thread_count"], compact["other_protected_thread_count"]), (2, 0))
        # Another user, a setuid program of that user (real user 1000), and a runner that is root itself.
        for options in (dict(uid="1000"), dict(runner=0)):
            with self.subTest(options=options):
                tasks, failures = audit(**options)
                self.assertEqual(len(failures), 2)
                self.assertEqual(MODULE.node_processes(tasks), [])
        # A root process that stays off the protected CPUs is not of interest.
        tasks, failures = audit(cpus="0-1")
        self.assertEqual((failures, MODULE.node_processes(tasks)), ([], []))

    def test_node_processes_are_limited_over_the_run(self):
        def process(seconds, pid=50, start=7):
            return dict(pid=pid, name="service", executable="/usr/sbin/service", affinity=[0, 2],
                        start_ticks=start, cpu_seconds=seconds)

        def usage(end, load, start=(), records=(), wall=1000.0):
            protocol = MODULE.make_protocol() | {"host": dict(
                protected_cpus=[2, 3], clock_ticks_per_second=100,
                run_start=dict(monotonic=5.0, node_processes=list(start), busy_seconds={"2": 10.0, "3": 1.0}))}
            completion = dict(run_end=dict(monotonic=5.0 + wall, node_processes=list(end),
                                           busy_seconds={"2": 10.0 + load, "3": 1.0}))
            return MODULE.node_process_usage(protocol, records, completion)

        worker = dict(user_seconds=500.0, system_seconds=100.0)
        # 1 % of 1000 s is 10 s. Time before the run does not count, and time spent
        # elsewhere does not either: the protected CPUs bound it by their own load.
        for used, other, accepted in ((9.0, 50.0, True), (11.0, 50.0, False), (400.0, 9.0, True), (400.0, 11.0, False)):
            with self.subTest(used=used, other=other):
                rows, failures = usage([process(70.0 + used)], 600.0 + other, [process(70.0)], [worker])
                self.assertEqual(not failures, accepted)
                self.assertAlmostEqual(rows[0]["run_cpu_seconds"], used)
                self.assertAlmostEqual(rows[0]["protected_cpu_seconds_bound"], min(used, other))
                self.assertEqual((rows[0]["name"], rows[0]["affinity"]), ("service", [0, 2]))
        # Processes that ended before the run did, seen during a sample or around it.
        marked = dict(pid=61, tid=61, executable="x", affinity=[2], node_process=dict(name="x", start_ticks=9, cpu_seconds=12.0))
        for record in (dict(node_processes=[process(12.0)]), dict(affinity_audit_before=[marked]),
                       dict(affinity_audit_after=[marked])):
            with self.subTest(record=record):
                self.assertEqual(len(usage([], 650.0, [], [worker | record])[1]), 1)
        # A reused PID is another process.
        rows, _ = usage([process(3.0, start=8)], 650.0, [process(70.0)], [worker])
        self.assertEqual([row["run_cpu_seconds"] for row in rows], [0.0, 3.0])
        for wall in (0.0, float("nan")):
            with self.assertRaises(ValueError):
                usage([], 0.0, wall=wall)

    def test_worker_output_is_strict_and_finite(self):
        config = next(MODULE.schedule(MODULE.make_protocol()))[1]
        good = worker_result(config)
        self.assertEqual(MODULE.validate_result(json.dumps(good), config, "a" * 40), good)
        for field, value in (("seconds", 0), ("seconds", float("nan")),
                             ("release", False), ("terms", 7),
                             ("build_commit", "unrecorded"), ("relative_error", -1),
                             ("reference", {}), ("thread_env", {})):
            with self.subTest(field=field, value=value):
                bad = good | {field: value}
                with self.assertRaises(ValueError):
                    MODULE.validate_result(json.dumps(bad), config, "a" * 40)
        full = cycle_count(1.0)
        # Missing, zero or partial counts: the counter was off, never ran, or shared its hardware.
        for used in (None, {}, 5, full | {"cycles": 0}, full | {"cycles": 2e9}, full | {"cycles": True},
                     full | {"running_ns": 0}, full | {"running_ns": 800_000_000}, full | {"running_ns": 1_000_000_001}, cycle_count(0.8), cycle_count(-1.0)):
            with self.subTest(cpu_cycles=used), self.assertRaises(ValueError):
                MODULE.validate_result(json.dumps(good | {"cpu_cycles": used}), config, "a" * 40)
        for bad in ("{}", "[]", "garbage", json.dumps(good) + "\n{}"):
            with self.assertRaises(ValueError):
                MODULE.validate_result(bad, config, "a" * 40)


class AnalysisTests(unittest.TestCase):

    def test_saved_run_requires_completion_build_and_unchanged_raw_evidence(self):
        protocol, records = report_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            build = dict(commit="a" * 40, source_sha256="b" * 64, cargo_lock_sha256="c" * 64,
                         binary_sha256="d" * 64, cargo_config_sha256={"/fixture/.cargo/config.toml": None},
                         profile="release", cpu_backend=dict(package_id="tenferro-cpu@0.13.0", features=[]),
                         features=["fourier"],
                         build_command=["cargo", "build", "--locked", "--release", "-p", "tensor4all-benchmarks",
                                        "--example", "sum_benchmark", "--message-format=json", "--features", "fourier"],
                         cargo_profile=dict(opt_level="3", debug_assertions=False, overflow_checks=False))
            MODULE.write_json(root / "build.json", build)
            protocol["provenance"] |= {key: build[key] for key in ("source_sha256", "cargo_lock_sha256", "binary_sha256", "cargo_config_sha256")}
            protocol["provenance"]["build_sha256"] = MODULE.digest(root / "build.json")
            MODULE.verify_saved_build(protocol, build)
            default_only = build | {"features": [], "build_command": build["build_command"][:-2]}
            for invalid in (default_only, default_only | {"features": ["fourier"]},
                            build | {"features": []}, build | {"features": "fourier"},
                            build | {"cpu_backend": None},
                            build | {"cpu_backend": {"package_id": "", "features": []}}):
                with self.assertRaises(ValueError):
                    MODULE.verify_saved_build(protocol, invalid)
            audit = [dict(pid=100, tid=100, affinity=[0])]
            protocol["host"] = dict(measured_cpu=2, observer_cpus=[0], protected_cpus=[2, 3],
                                    initial_affinity=[0, 2], runner_affinity=[0], affinity_audit=audit,
                                    kernel=dict(system="Linux"), clock_ticks_per_second=100, runner_uid=1000,
                                    run_start=dict(monotonic=0.0, node_processes=[], busy_seconds={"2": 0.0, "3": 0.0}),
                                    frequencies=snapshot(), boost=BOOST, busy_frequency_khz=[2000000.0, 2000000.0],
                                    toolchain=dict(rustc="rustc 1.96.0", cargo="cargo 1.96.0"))
            for index, record in enumerate(records):
                record.update(index=index, pid=101, process_seconds=2.1, user_seconds=2.0, system_seconds=0.0,
                              timed_out=False, idle_busy_fraction={"2": 0.0, "3": 0.0},
                              external_busy_seconds=0.0, protected_busy_seconds={"2": 2.0, "3": 0.0},
                              affinity_audit_before=audit, affinity_audit_after=audit,
                              started_utc="2026-12-14T00:00:00+00:00", boost_before=BOOST, boost_after=BOOST,
                              frequency_before=snapshot(), frequency_after=snapshot(),
                              runtime_affinity_audits=[dict(monotonic=1.0, tasks_sha256="e" * 64,
                                  task_count=2, worker_thread_count=1, worker_cpus=[2], other_protected_thread_count=0)])
                for stream, text in (("stdout", json.dumps(record["result"])), ("stderr", "")):
                    path = root / "raw" / f"{index:04d}.{stream}"
                    path.write_text(text)
                    record[stream + "_sha256"] = MODULE.digest(path)
            MODULE.write_json(root / "protocol.json", protocol)
            (root / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            self.assertEqual(MODULE.analyze_saved(root)["status"], "INCONCLUSIVE")
            completion = dict(complete=True, final_provenance=protocol["provenance"], final_affinity_audit=[dict(pid=100, tid=100, affinity=[0])], validity_failures=[],
                run_end=dict(monotonic=3.0 * len(records), node_processes=[], busy_seconds={"2": 2.1 * len(records), "3": 0.0}),
                protocol_sha256=MODULE.digest(root / "protocol.json"), samples_sha256=MODULE.digest(root / "samples.jsonl"))
            MODULE.write_json(root / "completion.json", completion)
            saved = MODULE.analyze_saved(root)
            self.assertEqual(saved["status"], "PASS")
            self.assertEqual(saved["node_processes"], [])
            # A node process is listed in the summary, and refused above 1 % of a core.
            service = dict(pid=50, name="service", executable="service", affinity=[0, 2], start_ticks=7)
            for share, status in ((0.005, "PASS"), (0.02, "INCONCLUSIVE")):
                used = share * completion["run_end"]["monotonic"]
                end = completion["run_end"] | {"node_processes": [service | {"cpu_seconds": used}]}
                MODULE.write_json(root / "completion.json", completion | {"run_end": end}, mode="w")
                summary = MODULE.analyze_saved(root)
                self.assertEqual(summary["status"], status, summary["validity_failures"])
                self.assertAlmostEqual(summary["node_processes"][0]["run_cpu_seconds"], used)
            MODULE.write_json(root / "completion.json", {k: v for k, v in completion.items() if k != "run_end"}, mode="w")
            self.assertEqual(MODULE.analyze_saved(root)["status"], "INCONCLUSIVE")
            MODULE.write_json(root / "completion.json", completion, mode="w")
            # summary.json carries the run's provenance, toolchain, clock policy and spread.
            self.assertEqual(saved["provenance"]["commit"], "a" * 40)
            self.assertEqual(saved["provenance"]["binary_sha256"], "d" * 64)
            self.assertEqual(saved["provenance"]["toolchain"]["rustc"], "rustc 1.96.0")
            self.assertEqual(saved["provenance"]["boost"], BOOST)
            self.assertEqual(saved["provenance"]["clock_policy"]["2"]["scaling_governor"], "performance")
            self.assertEqual(saved["frequency_ratio"], 1.0)
            self.assertTrue(all(row["frequency_ratio"] == 1.0 for row in saved["principal"]))

            def at_frequency(record, khz):
                result = record["result"]
                return record | {"result": result | {"cpu_cycles": cycle_count(result["seconds"], float(khz))}}

            # The default bound is 0.8 ** -0.5 = 1.118: a 1.25x clock gap (4.0 vs
            # 3.2 GHz) would by itself produce the 0.8 time ratio the gate reports.
            self.assertAlmostEqual(protocol["max_frequency_ratio"], 0.8 ** -0.5)
            baseline = next(record for record in records if record["config"]["method"] == "balanced")
            aci = next(record for record in records if record["config"]["method"] == "aci")
            low = at_frequency(baseline, "1900000")
            MODULE.verify_saved_host(protocol, [low, at_frequency(aci, "2000000")], completion)
            with self.assertRaisesRegex(ValueError, "frequency drift"):
                MODULE.verify_saved_host(protocol, [low, at_frequency(aci, "2200000")], completion)
            with self.assertRaisesRegex(ValueError, "frequency drift"):
                MODULE.verify_saved_host(protocol, [at_frequency(baseline, "3200000"), at_frequency(aci, "4000000")], completion)
            # The endpoints are read while the CPU is idle: they are kept, but not compared.
            at_3ghz = protocol | {"host": protocol["host"] | {"busy_frequency_khz": [2990000.0, 3000000.0]}}
            MODULE.verify_saved_host(at_3ghz, [at_frequency(baseline, "3000000"), at_frequency(aci, "2985000")], completion)
            # Samples that agree with each other must also agree with the busy baseline.
            with self.assertRaisesRegex(ValueError, "frequency drift"):
                MODULE.verify_saved_host(at_3ghz, [at_frequency(baseline, "2000000"), at_frequency(aci, "2000000")], completion)
            for bad in (None, [], [2000000.0], [0.0, 2000000.0], {"2": [2000000.0, 2000000.0]}):
                with self.subTest(baseline=bad), self.assertRaises(ValueError):
                    MODULE.verify_saved_host(protocol | {"host": protocol["host"] | {"busy_frequency_khz": bad}},
                                             [records[0]], completion)
            # A summation at 2 GHz after priming at 3 GHz: only its own cycles count.
            with self.assertRaisesRegex(ValueError, "frequency drift"):
                MODULE.verify_saved_host(at_3ghz, [at_frequency(aci, "2000000")], completion)
            # Clock policy and host boost state must stay as frozen at preflight.
            for key, value in (
                ("frequency_after", snapshot() | {"2": snapshot()["2"] | {"scaling_max_freq": "3500000"}}),
                ("frequency_before", snapshot() | {"3": snapshot()["3"] | {"scaling_governor": "schedutil"}}),
                ("frequency_after", snapshot() | {"2": snapshot()["2"] | {"boost": "1"}}),
                ("boost_after", BOOST | {"cpufreq/boost": "1"}),
                ("boost_before", BOOST | {"intel_pstate/no_turbo": "0"}),
            ):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "policy|boost"):
                    MODULE.verify_saved_host(protocol, [records[0] | {key: value}], completion)
            for missing in ("started_utc", "boost_before", "boost_after"):
                with self.subTest(missing=missing), self.assertRaises((KeyError, ValueError)):
                    MODULE.verify_saved_host(protocol, [{k: v for k, v in records[0].items() if k != missing}],
                                             completion)
            with self.assertRaises(ValueError):
                MODULE.verify_saved_host(protocol, [records[0] | {"started_utc": "yesterday"}], completion)
            for used in (None, {}, cycle_count(0.5) | {"enabled_ns": 10**9}):
                broken = records[0] | {"result": records[0]["result"] | {"cpu_cycles": used}}
                with self.subTest(cpu_cycles=used), self.assertRaises(ValueError):
                    MODULE.verify_saved_host(protocol, [broken], completion)
            # A marked node process may overlap, unless the runner was root; nothing else may.
            stray = dict(pid=50, tid=50, affinity=[0, 2])
            node = stray | {"node_process": dict(name="service", start_ticks=7, cpu_seconds=0.0)}
            marked = records[0] | {"affinity_audit_before": [*audit, node]}
            MODULE.verify_saved_host(protocol, [marked], completion)
            by_root = protocol | {"host": protocol["host"] | {"runner_uid": 0}}
            for host, record in ((by_root, marked), (protocol, records[0] | {"affinity_audit_before": [*audit, stray]})):
                with self.assertRaisesRegex(ValueError, "overlaps protected"):
                    MODULE.verify_saved_host(host, [record], completion)
            for limit in (float("nan"), 10**310):
                with self.subTest(limit=limit):
                    (root / "protocol.json").write_text(json.dumps(protocol | {"max_frequency_ratio": limit}))
                    completion["protocol_sha256"] = MODULE.digest(root / "protocol.json")
                    MODULE.write_json(root / "completion.json", completion, mode="w")
                    self.assertEqual(MODULE.analyze_saved(root)["status"], "INCONCLUSIVE")
            MODULE.write_json(root / "protocol.json", protocol, mode="w")
            completion["protocol_sha256"] = MODULE.digest(root / "protocol.json")

            for key, value in (
                ("frequency_before", {}),
                ("frequency_after", {"2": {"scaling_cur_freq": "2000000"}, "3": {"scaling_cur_freq": None}}),
                ("protected_busy_seconds", {"2": 2.0}),
                ("protected_busy_seconds", {"2": 2.0, "3": 1.0}),
                ("protected_busy_seconds", {"2": 20.0, "3": 0.0}),
                ("runtime_affinity_audits", [dict(monotonic=1.0, tasks_sha256="e" * 64, task_count=2,
                    worker_thread_count=1, worker_cpus=[3], other_protected_thread_count=0)]),
            ):
                with self.subTest(key=key, value=value), self.assertRaises((KeyError, ValueError)):
                    MODULE.verify_saved_host(protocol, [records[0] | {key: value}], completion)
            missing_audit = records[0].pop("runtime_affinity_audits")
            (root / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            completion["samples_sha256"] = MODULE.digest(root / "samples.jsonl")
            MODULE.write_json(root / "completion.json", completion, mode="w")
            self.assertEqual(MODULE.analyze_saved(root)["status"], "INCONCLUSIVE")
            records[0]["runtime_affinity_audits"] = missing_audit
            (root / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            completion["samples_sha256"] = MODULE.digest(root / "samples.jsonl")
            MODULE.write_json(root / "completion.json", completion, mode="w")
            (root / "raw/0000.stdout").write_text("corrupted")
            self.assertEqual(MODULE.analyze_saved(root)["status"], "INCONCLUSIVE")

            # Without a launch there are no raw streams; after one, they are always checked.
            for path in (root / "raw").glob("0000.*"):
                path.unlink()
            stub = {key: records[0][key] for key in ("index", "repetition", "config")}
            stub |= dict(error="audit failed", validity_failures=["audit failed"])
            for record, complaint in ((stub, False), (stub | {"exit_code": 0}, True)):
                with self.subTest(launched=complaint):
                    lines = [record, *records[1:]]
                    (root / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
                    completion["samples_sha256"] = MODULE.digest(root / "samples.jsonl")
                    MODULE.write_json(root / "completion.json", completion, mode="w")
                    summary = MODULE.analyze_saved(root)
                    self.assertEqual(summary["status"], "INCONCLUSIVE")
                    self.assertEqual("evidence" in " ".join(summary["validity_failures"]), complaint)

    def test_all_gates_pass_and_smoke_is_not_promotion(self):
        protocol, records = report_fixture()
        summary = MODULE.analyze(protocol, records)
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(len(summary["principal"]), 3)
        self.assertEqual(summary["principal"][0]["pairwise_ratio_ci95"], [0.5, 0.5])
        protocol, records = report_fixture(smoke=True)
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "INCONCLUSIVE")

    def test_missing_failed_duplicate_and_no_accurate_arm_are_inconclusive(self):
        protocol, records = report_fixture()
        missing_density = [r for r in records if r["config"]["method"] != "density"]
        failed = copy.deepcopy(records)
        failed[0] = failed[0] | {"error": "worker failed", "exit_code": 1}
        inaccurate = copy.deepcopy(records)
        for record in inaccurate:
            if record["config"]["method"] == "balanced":
                record["result"]["relative_error"] = 1.0
        for rows in (records[:-1], missing_density, failed, records + [records[0]], inaccurate):
            with self.subTest(count=len(rows)):
                self.assertEqual(MODULE.analyze(protocol, rows)["status"], "INCONCLUSIVE")

    def test_fastest_accurate_configuration_requires_all_its_repeats(self):
        protocol, records = report_fixture()
        for record in records:
            if record["config"]["method"] == "aci":
                loose = record["config"]["tolerance"] == 1e-8
                scale_seconds(record, (0.1 if loose else 0.6) / record["result"]["seconds"])
                if loose and record["repetition"] == 4:
                    record["result"]["relative_error"] = 1.0
        summary = MODULE.analyze(protocol, records)
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["principal"][0]["selected"]["aci"]["config"]["tolerance"], 1e-10)
        self.assertEqual(summary["principal"][0]["pairwise_ratio_ci95"], [0.6, 0.6])


    def test_reference_identity_and_cancellation_definition_are_shared(self):
        protocol, records = report_fixture()
        records[0]["result"]["reference"]["weighted_re"] = 100.0
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "INCONCLUSIVE")
        protocol, records = report_fixture()
        records[0]["result"]["cancellation_fraction"] = 0.99
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "INCONCLUSIVE")

    def test_fastest_pairwise_both_orders_and_insufficient_speed_fail(self):
        protocol, records = report_fixture()
        for record in records:
            if record["config"]["method"] == "balanced":
                scale_seconds(record, (0.55) / record["result"]["seconds"])
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "FAIL")
        protocol, records = report_fixture()
        for record in records:
            record["result"]["cancellation_fraction"] = 0.05
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "FAIL")


    def test_saved_analysis_rejects_weakened_or_truncated_protocol(self):
        protocol, records = report_fixture()
        protocol["cases"] = protocol["cases"][:1]
        records = [r for r in records if r["config"]["family"] == "fourier" and r["config"]["size"] == 4]
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "INCONCLUSIVE")
        protocol, records = report_fixture()
        protocol["repetitions"] = 1
        records = [r for r in records if r["repetition"] == 0]
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "INCONCLUSIVE")

    def test_frequency_bound_cannot_explain_the_time_gate(self):
        protocol, records = report_fixture()
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "PASS")
        self.assertIsNone(MODULE.parser().parse_args([]).max_frequency_ratio)
        for loose in (1.25, 1.12, float("nan")):
            with self.subTest(max_frequency_ratio=loose):
                summary = MODULE.analyze(protocol | {"max_frequency_ratio": loose}, records)
                self.assertEqual(summary["status"], "INCONCLUSIVE")
        # A stricter time gate admits only a proportionally stricter frequency bound.
        strict = MODULE.make_protocol(time_ratio_limit=0.9)
        self.assertAlmostEqual(strict["max_frequency_ratio"], 0.9 ** -0.5)
        weak = MODULE.analyze(protocol | {"max_node_process_fraction": 0.02}, records)
        self.assertIn("full gate bound weakened: max_node_process_fraction", weak["validity_failures"])
        summary = MODULE.analyze(protocol | {"time_ratio_limit": 0.9}, records)
        self.assertIn("frequency could explain the time gate", " ".join(summary["validity_failures"]))

    def test_cancellation_minimum_must_be_a_positive_number(self):
        protocol, records = report_fixture()
        for minimum in (float("nan"), float("inf"), 0.0):
            with self.subTest(cancellation_fraction_min=minimum), \
                    self.assertRaisesRegex(ValueError, "cancellation_fraction_min"):
                MODULE.analyze(protocol | {"cancellation_fraction_min": minimum}, records)

    def test_principal_rows_report_the_observed_frequency_spread(self):
        protocol, records = report_fixture()
        protocol["host"] = dict(measured_cpu=2)
        for record in records:
            khz = 2100000.0 if record["config"]["method"] == "aci" else 2000000.0
            idle = {"2": {"scaling_cur_freq": "800000"}}
            record.update(frequency_before=idle, frequency_after=idle)
            record["result"]["cpu_cycles"] = cycle_count(record["result"]["seconds"], khz)
        summary = MODULE.analyze(protocol, records)
        self.assertEqual(summary["status"], "PASS")
        for row in summary["principal"]:
            self.assertAlmostEqual(row["frequency_ratio"], 1.05)
        self.assertIn(summary["arms"][0]["frequency_khz"][1], (2000000.0, 2100000.0))
        self.assertIsNone(MODULE.measured_frequency_range([{}]))

    def test_host_noise_and_invalid_output_cannot_pass(self):
        protocol, records = report_fixture()
        records[0]["validity_failures"] = ["affinity changed"]
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "INCONCLUSIVE")
        protocol, records = report_fixture()
        records[0]["result"]["checksum"]["sum_sq"] = float("inf")
        self.assertEqual(MODULE.analyze(protocol, records)["status"], "INCONCLUSIVE")
        # Two outlier repetitions are retained, and the median absolute
        # deviation ignores them: the run still passes.
        protocol, records = report_fixture()
        for record in records:
            if record["repetition"] in (0, 1):
                scale_seconds(record, 10)
        summary = MODULE.analyze(protocol, records)
        self.assertEqual(summary["status"], "PASS", summary["validity_failures"])
        self.assertTrue(all(arm["relative_mad"] == 0 for arm in summary["arms"]))
        # A spread central triplet (1, 2, 3, 4, 5: relative MAD 1/3 > 0.20)
        # invalidates the experiment, for the dispersion reason alone.
        protocol, records = report_fixture()
        for record in records:
            scale_seconds(record, (1 + record["repetition"]))
        summary = MODULE.analyze(protocol, records)
        self.assertEqual(summary["status"], "INCONCLUSIVE")
        self.assertTrue(summary["validity_failures"])
        self.assertTrue(all(failure.startswith("relative MAD") for failure in summary["validity_failures"]),
                        summary["validity_failures"])



class ProcessTests(unittest.TestCase):
    def test_wait4_raw_logs_thread_environment_and_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "worker.py"
            binary.write_text("import os, json, sys\n"
                "print(json.dumps({k: os.getenv(k) for k in sys.argv[1:]}))\n"
                "print('diagnostic retained', file=sys.stderr)\n")
            result = MODULE.run_process([sys.executable, str(binary), *MODULE.THREADS],
                root / "sample", os.environ | dict.fromkeys(MODULE.THREADS, "1"), timeout=5)
            self.assertEqual(result["exit_code"], 0)
            self.assertGreater(result["peak_rss_kib"], 0)
            self.assertEqual(json.loads((root / "sample.stdout").read_text()), dict.fromkeys(MODULE.THREADS, "1"))
            self.assertIn("diagnostic retained", (root / "sample.stderr").read_text())
            tasks = [dict(pid=100, tid=i, affinity=[0], executable="observer" + "x" * 100) for i in range(500)]
            tasks += [dict(pid=101, tid=501, affinity=[2]), dict(pid=101, tid=502, affinity=[2])]
            compact = MODULE.compact_affinity_audit(tasks, 101, 2, {2, 3})
            self.assertEqual(compact["task_count"], 502)
            self.assertEqual(compact["worker_thread_count"], 2)
            self.assertEqual(compact["worker_cpus"], [2])
            self.assertLess(len(json.dumps(compact)), 512)
            result = MODULE.run_process([sys.executable, "-c", "import time; time.sleep(10)"],
                root / "timeout", os.environ.copy(), timeout=0.05)
            self.assertTrue(result["timed_out"])
            self.assertNotEqual(result["exit_code"], 0)

    def test_idle_counter_accounting_and_external_noise(self):
        before = {2: [100, 0, 0, 900, 0, 0, 0, 0, 0, 0]}
        after = {2: [110, 0, 0, 990, 0, 0, 0, 0, 0, 0]}
        self.assertAlmostEqual(MODULE.cpu_busy_fraction(before[2], after[2]), 0.1)
        self.assertGreater(MODULE.cpu_busy_fraction(before[2], after[2]), 0.02)
        with self.assertRaises(ValueError):
            MODULE.cpu_busy_fraction(before[2], before[2])
        frequency = {"2": {"scaling_cur_freq": "2000000"}, "3": {"scaling_cur_freq": "2000000"}}
        self.assertEqual(MODULE.frequency_values(frequency, {2, 3}), {"2": 2000000.0, "3": 2000000.0})
        for missing in ({}, {"2": {"scaling_cur_freq": None}},
                        {"2": {"scaling_cur_freq": "0"}, "3": {"scaling_cur_freq": "2000000"}}):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                MODULE.frequency_values(missing, {2, 3})


    def test_failed_monitor_invalidates_the_sample_but_not_the_run(self):
        calls = []

        def monitor(pid):
            calls.append(pid)
            raise ValueError("audit failed")

        with tempfile.TemporaryDirectory() as directory:
            result = MODULE.run_process([sys.executable, "-c", "import time; time.sleep(0.3); print('done')"],
                Path(directory) / "sample", os.environ.copy(), timeout=30, monitor=monitor)
            self.assertEqual((Path(directory) / "sample.stdout").read_text(), "done\n")
        self.assertEqual((result["exit_code"], result["validity_failures"], len(calls)), (0, ["audit failed"], 1))

    def test_failed_worker_keeps_its_record(self):
        def observe(script, audits=None):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                (output / "raw").mkdir()
                binary = output / "worker"
                binary.write_text("#!/bin/sh\n" + script)
                binary.chmod(0o755)
                protocol = MODULE.make_protocol(idle_seconds=0.01)
                protocol.update(host=dict(measured_cpu=2, protected_cpus=[2, 3], observer_cpus=[0], frequencies=snapshot(),
                                          boost=BOOST, clock_ticks_per_second=100), provenance=dict(commit="a" * 40))
                config = next(iter(MODULE.schedule(protocol)))[1]
                self.result = json.dumps(worker_result(config))
                (output / "result.json").write_text(self.result)
                ticks = iter(range(0, 1000, 100))
                with patch.object(MODULE, "check_immutable"), patch.object(MODULE, "pin_and_count"), \
                        patch.object(MODULE, "audit_affinities", side_effect=audits,
                                     return_value=[dict(pid=1, tid=1, affinity=[0])]), \
                        patch.object(MODULE, "cpu_counters", lambda _: (lambda t: {k: [0, 0, 0, t, 0, 0, 0, 0] for k in (2, 3)})(next(ticks))), \
                        patch.object(MODULE, "frequencies", lambda _: snapshot()), \
                        patch.object(MODULE, "boost_state", return_value=BOOST):
                    return MODULE.observe(binary, config, 0, 0, output, protocol, output, None, {2: (2e6, 2e6)})
        record = observe("echo broken >&2; exit 3\n")
        self.assertEqual((record["exit_code"], record["error"]), (3, "worker exit 3 (raw stderr retained)"))
        self.assertEqual((record["validity_failures"], len(record["stderr_sha256"])), ([], 64))
        record = observe('cat "$(dirname "$0")/result.json"\n')
        self.assertNotIn("error", record)
        self.assertEqual(record["validity_failures"], [])

        def fail_after_exit(*_, worker_pid=None, **__):
            calls.append(worker_pid)
            if worker_pid is None and len(calls) > 1:
                raise ValueError("stray thread after the sample")
            return [dict(pid=1, tid=1, affinity=[0])]
        calls = []
        record = observe("exit 0\n", fail_after_exit)
        self.assertEqual((record["exit_code"], record["error"]), (0, "stray thread after the sample"))
        self.assertEqual(record["validity_failures"], ["stray thread after the sample"])
        self.assertEqual((len(record["stdout_sha256"]), len(record["stderr_sha256"])), (64, 64))

    @staticmethod
    def counter_file(root, khz):
        """Readings as the kernel returns them, one slice of 0.05 s at each of these kHz."""
        words, rows = [0, 0, 0], [[0, 0, 0]]
        for value in khz:
            words = [old + new for old, new in zip(words, cycle_count(0.05, value).values())]
            rows.append(words)
        path = root / "counter"
        path.write_bytes(b"".join(struct.pack("=3Q", *row) for row in rows))
        return path

    def test_busy_loop_reads_its_own_counter(self):
        with tempfile.TemporaryDirectory() as directory:
            def measure(khz):
                path = self.counter_file(Path(directory), khz)

                def pin_and_count(cpu):
                    self.assertEqual(cpu, 2)
                    os.dup2(os.open(path, os.O_RDONLY), 0)

                with patch.object(MODULE, "open_cycle_counter", lambda: os.open(os.devnull, os.O_RDONLY)), \
                        patch.object(MODULE, "pin_and_count", pin_and_count):
                    return MODULE.busy_baseline(2, 1.0, 1.1)
            # The first slice, in which the clock may still rise, does not count.
            low, high = measure([800000.0] + [2900000.0] * 9 + [2990000.0] * 10)
            self.assertAlmostEqual(low, 2900000.0, delta=1)
            self.assertAlmostEqual(high, 2990000.0, delta=1)
            with self.assertRaisesRegex(ValueError, "before sampling: frequency drift"):
                measure([2990000.0] * 19 + [2000000.0])
            with self.assertRaisesRegex(ValueError, "busy loop"):
                measure([2990000.0] * 5)

    def test_cycle_counter_counts_or_names_the_requirement(self):
        try:
            descriptor = MODULE.open_cycle_counter()
        except ValueError as error:
            self.assertRegex(str(error), "perf_event_paranoid|no CPU cycle counter")
            return
        try:
            before = struct.unpack("=3Q", os.read(descriptor, 24))
            end = time.monotonic() + 0.1
            while time.monotonic() < end:
                pass
            after = struct.unpack("=3Q", os.read(descriptor, 24))
        finally:
            os.close(descriptor)
        used = dict(zip(("cycles", "enabled_ns", "running_ns"), (b - a for a, b in zip(before, after))))
        self.assertGreater(MODULE.average_khz(used, 0.05), 100000.0)


class ProvenanceTests(unittest.TestCase):

    def test_build_environment_refuses_overrides_and_never_records_tokens(self):
        for key in ("CARGO_PROFILE_RELEASE_OPT_LEVEL", "CARGO_BUILD_TARGET", "RUSTFLAGS", "RUSTC_WRAPPER",
                    "LD_PRELOAD", "LD_LIBRARY_PATH"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                MODULE.build_environment({key: "override"}, "a" * 40)
        env, recorded = MODULE.build_environment({"CARGO_REGISTRIES_PRIVATE_TOKEN": "secret",
                                                   "CARGO_TARGET_DIR": "/tmp/target"}, "a" * 40)
        self.assertEqual(env["CARGO_REGISTRIES_PRIVATE_TOKEN"], "secret")
        self.assertNotIn("secret", json.dumps(recorded))
        self.assertEqual(recorded["CARGO_TARGET_DIR"], "/tmp/target")
        # C toolchain inputs a build script reads are recorded, per-target forms included.
        compilers = {"CC": "clang", "CFLAGS": "-O2", "CC_x86_64_unknown_linux_gnu": "gcc-14",
                     "TARGET_CFLAGS": "-march=x86-64-v2", "CXXFLAGS": "-O3", "HOME": "/home/me"}
        _, recorded = MODULE.build_environment(compilers, "a" * 40)
        self.assertEqual({key: recorded[key] for key in compilers if key != "HOME"},
                         {key: value for key, value in compilers.items() if key != "HOME"})
        self.assertNotIn("HOME", recorded)

    def test_existing_output_is_not_modified(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing"
            output.mkdir()
            (output / "evidence").write_text("original")
            with patch.object(MODULE.platform, "system", return_value="Linux"):
                code = MODULE.main(["--output", str(output), "--cpu", "2", "--observer-cpus", "0"])
            self.assertEqual(code, 2)
            self.assertEqual(sorted(path.name for path in output.iterdir()), ["evidence"])

    def test_build_record_reads_features_and_cpu_backend_from_cargo(self):
        def artifact(name, kind, features, **extra):
            return json.dumps(dict(reason="compiler-artifact", package_id=f"fixture#{name}@0.1.0",
                                   target=dict(name=name, kind=[kind]), features=features, **extra))
        release = dict(opt_level="3", debug_assertions=False, overflow_checks=False)
        worker = artifact("sum_benchmark", "example", ["fourier"], profile=release,
                          executable="/fixture/sum_benchmark")
        backend = artifact("tenferro_cpu", "lib", ["b", "a"])
        lines = [artifact("tenferro_cpu_basic", "lib", []), backend, worker,
                 json.dumps(dict(reason="build-finished", success=True))]
        binary, profile, features, cpu_backend = MODULE.parse_build_output(lines)
        self.assertEqual((binary, profile, features), (Path("/fixture/sum_benchmark").resolve(), release, ["fourier"]))
        self.assertEqual(cpu_backend, dict(package_id="fixture#tenferro_cpu@0.1.0", features=["a", "b"]))
        debug = artifact("sum_benchmark", "example", ["fourier"], executable="/fixture/sum_benchmark",
                         profile=release | {"debug_assertions": True})
        no_fourier = artifact("sum_benchmark", "example", [], profile=release,
                              executable="/fixture/sum_benchmark")
        unnamed = json.dumps(json.loads(backend) | {"package_id": None})
        for invalid in ([worker], [backend], [backend, backend, worker], [backend, debug],
                        [backend, no_fourier], [unnamed, worker]):
            with self.subTest(lines=invalid), self.assertRaises(ValueError):
                MODULE.parse_build_output(invalid)

    def test_checkout_binary_and_manifest_are_frozen(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as cargo_directory, \
                patch.dict(os.environ, {"CARGO_HOME": cargo_directory}):
            repo = Path(directory)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            source = repo / "Cargo.lock"
            source.write_text("version = 4\n")
            subprocess.run(["git", "-C", str(repo), "add", "Cargo.lock"], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                            "user.email=test@example.com", "commit", "-qm", "fixture"], check=True)
            binary = repo.parent / (repo.name + "-worker")
            manifest = repo.parent / (repo.name + "-build.json")
            try:
                binary.write_bytes(b"binary")
                commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
                manifest.write_text(json.dumps(dict(commit=commit, profile="release",
                    cpu_backend=dict(package_id="tenferro-cpu@0.13.0", features=[]), features=["fourier"],
                    build_command=["cargo", "build", "--release", "--locked"],
                    binary_sha256=MODULE.digest(binary), source_sha256=MODULE.source_digest(repo),
                    cargo_lock_sha256=MODULE.digest(source),
                    cargo_config_sha256=MODULE.cargo_config_snapshot(repo))))
                frozen = MODULE.provenance(repo, binary, manifest)
                self.assertEqual(frozen["commit"], commit)
                MODULE.check_immutable(repo, binary, manifest, frozen)
                config = Path(cargo_directory) / "config.toml"
                self.assertIsNone(frozen["cargo_config_sha256"][str(config.resolve())])
                original_manifest = manifest.read_text()
                config.write_text('[build]\njobs = 1\n# do-not-record\n')
                with self.assertRaises(ValueError):
                    MODULE.check_immutable(repo, binary, manifest, frozen)
                configured = json.loads(original_manifest)
                configured["cargo_config_sha256"] = MODULE.cargo_config_snapshot(repo)
                self.assertNotIn("do-not-record", json.dumps(configured))
                manifest.write_text(json.dumps(configured))
                frozen_configured = MODULE.provenance(repo, binary, manifest)
                config.write_text('[build]\njobs = 2\n# changed-config\n')
                with self.assertRaises(ValueError):
                    MODULE.check_immutable(repo, binary, manifest, frozen_configured)
                config.unlink()
                manifest.write_text(original_manifest)
                MODULE.check_immutable(repo, binary, manifest, frozen)
                binary.write_bytes(b"replaced")
                with self.assertRaises(ValueError):
                    MODULE.check_immutable(repo, binary, manifest, frozen)
                binary.write_bytes(b"binary")
                source.write_text("changed\n")
                with self.assertRaises(ValueError):
                    MODULE.provenance(repo, binary, manifest)
            finally:
                binary.unlink(missing_ok=True)
                manifest.unlink(missing_ok=True)

    def test_mode_combinations_are_refused_before_any_output(self):
        for options in (["--build-only", "--audit-only"], ["--build-only", "--prebuilt", "x"],
                        ["--audit-only", "--smoke"], ["--audit-only", "--prepare-only"],
                        ["--analyze", "x", "--build-only"], ["--target-cpu", "znver4"],
                        ["--build-only", "--target-cpu", "native"], ["--build-only", "--target-cpu", "a -C b"]):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "must-not-create"
                with patch.object(MODULE.platform, "system", return_value="Linux"):
                    self.assertEqual(MODULE.main([*options, "--output", str(output), "--cpu", "2",
                                                  "--observer-cpus", "0"]), 2)
                self.assertFalse(output.exists())

    def test_cli_help_and_platform_refusal(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("--observer-cpus", result.stdout)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "must-not-create"
            with patch.object(MODULE.platform, "system", return_value="Darwin"):
                self.assertEqual(MODULE.main(["--output", str(output), "--cpu", "2", "--observer-cpus", "0"]), 2)
            self.assertFalse(output.exists())


FAKE_CARGO = """#!/bin/sh
if [ "$1" = -V ]; then echo "cargo 1.96.0"; exit; fi
printf %s "$RUSTFLAGS|$CARGO_BUILD_TARGET" > "$FAKE_BUILD/worker"
echo '{"reason":"compiler-artifact","package_id":"tenferro-cpu@0.13.0","target":{"name":"tenferro_cpu","kind":["lib"]},"features":[]}'
echo '{"reason":"compiler-artifact","target":{"name":"sum_benchmark","kind":["example"]},"features":["fourier"],"executable":"'"$FAKE_BUILD"'/worker","profile":{"opt_level":"3","debug_assertions":false,"overflow_checks":false}}'
"""
FAKE_RUSTC = """#!/bin/sh
if [ "$1" = -Vv ]; then echo "rustc 1.96.0"; exit; fi
echo 'target_arch="x86_64"'
echo 'target_feature="avx512vnni"'
echo 'target_feature="sse4.1"'
"""
CPUINFO = "processor\t: 0\nflags\t\t: fpu sse4_1 avx512_vnni\nprocessor\t: 1\nflags\t\t: fpu sse4_1 avx512_vnni\n"


class SeparateBuildTests(unittest.TestCase):
    """--build-only on one machine, --prebuilt on another, with a fake Cargo."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.repo = self.root / "repo"
        (self.root / "cpuinfo").write_text(CPUINFO)
        tools = self.root / "tools"
        for path in (self.repo, tools, self.root / "cargo-home"):
            path.mkdir()
        for name, text in (("cargo", FAKE_CARGO), ("rustc", FAKE_RUSTC)):
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        (self.repo / "Cargo.lock").write_text("version = 4\n")
        self.commit("fixture")
        environment = {"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "FAKE_BUILD": str(self.root),
                       "CARGO_HOME": str(self.root / "cargo-home")}
        for patcher in (patch.dict(os.environ, environment), patch.object(MODULE.platform, "machine", return_value="x86_64"),
                        patch.object(MODULE.platform, "system", return_value="Linux"),
                        patch.object(MODULE, "PROC_CPUINFO", self.root / "cpuinfo"),
                        patch.object(MODULE, "__file__", str(self.repo / "scripts/run-sum-benchmark.py"))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.built = self.root / "built"
        self.assertEqual(MODULE.main(["--build-only", "--target-cpu", "znver4", "--output", str(self.built)]), 0)

    def commit(self, message):
        git = ["git", "-C", str(self.repo), "-c", "user.name=Test", "-c", "user.email=test@example.com"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", message], check=True)

    def load(self, name="run"):
        output = self.root / name
        output.mkdir()
        return MODULE.load_prebuilt(self.repo, self.built, output)

    def edit_build(self, **changes):
        path = self.built / "build.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | changes))

    def test_build_only_leaves_a_portable_directory(self):
        self.assertEqual(sorted(path.name for path in self.built.iterdir()), sorted(MODULE.PREBUILT_FILES))
        build = json.loads((self.built / "build.json").read_text())
        self.assertEqual((build["target_cpu"], build["machine"], build["target_features"]),
                         ("znver4", "x86_64", ["avx512vnni", "sse4.1"]))
        # Cargo saw the target CPU, and the record says so.
        flags = "-C target-cpu=znver4|x86_64-unknown-linux-gnu"
        self.assertEqual((self.built / "sum_benchmark").read_text(), flags)
        self.assertEqual(f"{build['environment']['RUSTFLAGS']}|{build['environment']['CARGO_BUILD_TARGET']}", flags)

    def test_prebuilt_is_accepted_on_a_host_with_other_cargo_configuration(self):
        (self.root / "cargo-home/config.toml").write_text("[build]\njobs = 1\n")
        (self.built / "sum_benchmark").chmod(0o644)  # as after a transfer that drops modes
        binary, manifest = self.load()
        self.assertTrue(os.access(binary, os.X_OK))
        self.assertEqual(binary.parent, self.root / "run")
        frozen = MODULE.provenance(self.repo, binary, manifest)
        MODULE.verify_saved_build(dict(provenance=frozen), frozen["build"])
        binary.write_bytes(b"replaced")
        with self.assertRaises(ValueError):
            MODULE.check_immutable(self.repo, binary, manifest, frozen)

    def test_prebuilt_mismatches_stop_the_run(self):
        original = (self.built / "build.json").read_text()
        for number, (reason, changes) in enumerate((
                ("commit", dict(commit="a" * 40)), ("source_sha256", dict(source_sha256="b" * 64)),
                ("cargo_lock_sha256", dict(cargo_lock_sha256="c" * 64)), ("binary hash", dict(binary_sha256="d" * 64)),
                ("release", dict(profile="debug")), ("--build-only", dict(build_only=False)),
                ("optimized release", dict(cargo_profile=dict(opt_level="2", debug_assertions=False, overflow_checks=False))),
                ("build.stderr", dict(build_stderr_sha256="e" * 64)), ("aarch64", dict(machine="aarch64")),
                ("avx512vbmi2", dict(target_features=["avx512vbmi2", "sse4.1"])))):
            self.edit_build(**changes)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.load(f"run{number}")
            (self.built / "build.json").write_text(original)
        (self.repo / "new.rs").write_text("")
        self.commit("another commit")
        with self.assertRaisesRegex(ValueError, "commit"):
            self.load("other-commit")
        (self.built / "build.stdout").unlink()
        with self.assertRaisesRegex(ValueError, "missing build.stdout"):
            self.load("incomplete")

    def test_every_cpu_must_have_the_target_features(self):
        self.assertEqual(MODULE.missing_cpu_features(["sse4.1", "avx512vnni"], CPUINFO), [])
        hybrid = CPUINFO + "processor\t: 2\nflags\t\t: fpu sse4_1\n"
        self.assertEqual(MODULE.missing_cpu_features(["sse4.1", "avx512vnni", "unknown"], hybrid), ["avx512vnni", "unknown"])
        with self.assertRaises(ValueError):
            MODULE.missing_cpu_features([], "")

    def test_prebuilt_run_needs_no_rust_on_the_host(self):
        for name in ("cargo", "rustc"):
            (self.root / "tools" / name).write_text("#!/bin/sh\nexit 99\n")
        toolchains = []

        def preflight(cpu, observers, toolchain=True, failures=None):
            toolchains.append(toolchain)
            return dict(protected_cpus=[2, 3], measured_cpu=2, observer_cpus=[0], frequencies=snapshot(), boost=BOOST,
                        toolchain=None)

        def observe(binary, config, repetition, index, output, *_):
            return dict(index=index, repetition=repetition, config=config, error="fixture", validity_failures=[])

        output = self.root / "measured"
        with patch.object(MODULE, "preflight", preflight), patch.object(MODULE, "observe", observe), \
                patch.object(MODULE, "busy_baseline", return_value=[2900000.0, 2990000.0]), \
                patch.object(MODULE, "cpu_counters", return_value={2: [0] * 8, 3: [0] * 8}), \
                patch.object(MODULE, "audit_affinities", return_value=[dict(pid=1, tid=1, affinity=[0])]):
            self.assertEqual(MODULE.main(["--prebuilt", str(self.built), "--output", str(output), "--cpu", "2",
                                          "--observer-cpus", "0"]), 2)
        self.assertEqual(toolchains, [False])
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["recorded_samples"], 1)
        frozen = json.loads((output / "protocol.json").read_text())
        self.assertEqual(frozen["host"]["busy_frequency_khz"], [2900000.0, 2990000.0])
        completion = json.loads((output / "completion.json").read_text())
        for marker in (frozen["host"]["run_start"], completion["run_end"]):
            self.assertEqual((marker["node_processes"], marker["busy_seconds"]), ([], {"2": 0.0, "3": 0.0}))
        self.assertEqual(summary["provenance"]["toolchain"]["rustc"], "rustc 1.96.0")


class HostAuditTests(unittest.TestCase):

    def audit(self, stray=(), khz=(2900000.0, 2990000.0), busy=0, policy=None, daemons=()):
        def affinities(proc, observers, protected, failures=None, **_):
            failures.extend(stray)
            return [dict(pid=1, tid=1, affinity=[0]), *daemons]

        def preflight(cpu, observers, toolchain=True, failures=None):
            self.assertFalse(toolchain)
            tasks = affinities(None, observers, {2, 3}, failures)
            return dict(protected_cpus=[2, 3], measured_cpu=cpu, frequencies=snapshot(), boost=BOOST, affinity_audit=tasks)

        def under_load(cpu, seconds):
            self.assertEqual((cpu, seconds), (2, 2.0))
            if khz is None:
                raise ValueError("cannot count CPU cycles")
            return list(khz)

        counters = iter([{2: [0] * 8, 3: [0] * 8}, {2: [busy, 0, 0, 100 - busy, 0, 0, 0, 0], 3: [0, 0, 0, 100, 0, 0, 0, 0]}])
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(MODULE.platform, "system", return_value="Linux"), \
                patch.object(MODULE, "preflight", preflight), patch.object(MODULE, "audit_affinities", affinities), \
                patch.object(MODULE, "cpu_counters", lambda _: next(counters)), \
                patch.object(MODULE, "frequency_under_load", under_load), \
                patch.object(MODULE, "boost_state", return_value=policy or BOOST), \
                patch.object(MODULE, "frequencies", lambda _: snapshot()), \
                patch.object(MODULE, "build_worker", side_effect=AssertionError("audit must not build")):
            output = Path(directory) / "audit"
            code = MODULE.main(["--audit-only", "--output", str(output), "--cpu", "2", "--observer-cpus", "0",
                                "--idle-seconds", "0.1"])
            self.assertEqual([path.name for path in output.iterdir()], ["audit.json"])
            return code, json.loads((output / "audit.json").read_text())

    def test_quiet_host_passes_without_build_or_samples(self):
        # The host snapshot has the idle clock, 2.0 GHz; only the clock under load is compared.
        daemon = dict(pid=7, tid=8, affinity=[0, 2], executable="slurmstepd: [77.batch]",
                      node_process=dict(name="slurmstepd", start_ticks=5, cpu_seconds=1.5))
        code, audit = self.audit(daemons=[daemon])
        self.assertEqual((code, audit["status"], audit["failures"]), (0, "AUDIT_OK", []))
        self.assertEqual(audit["idle_busy_fraction"], {"2": 0.0, "3": 0.0})
        self.assertEqual(audit["frequency_khz"], [2900000.0, 2990000.0])
        self.assertEqual(audit["accepted_node_processes"],
                         [dict(pid=7, executable="slurmstepd: [77.batch]", affinity=[0, 2], name="slurmstepd",
                               start_ticks=5, cpu_seconds=1.5, audit_cpu_seconds=0.0)])

    def test_each_host_problem_fails_and_all_are_listed(self):
        for count, options in ((2, dict(stray=["thread a", "thread b"])), (1, dict(busy=50)),
                               (1, dict(khz=(2000000.0, 3000000.0))), (1, dict(khz=None)),
                               (1, dict(policy={"cpufreq/boost": "1"})),
                               (2, dict(stray=["thread a"], busy=50))):
            with self.subTest(options=options):
                code, audit = self.audit(**options)
                self.assertEqual((code, audit["status"]), (2, "AUDIT_FAILED"))
                self.assertEqual(len(audit["failures"]), count, audit["failures"])

    def test_affinity_audit_collects_every_stray_thread_on_request(self):
        with tempfile.TemporaryDirectory() as directory:
            for pid in (100, 101):
                task = Path(directory) / str(pid) / "task" / str(pid)
                task.mkdir(parents=True)
                (task.parents[1] / "cmdline").write_bytes(b"agent\0")
                (task / "status").write_text("Cpus_allowed_list:\t0-2\n")
            failures = []
            MODULE.audit_affinities(Path(directory), {0, 1}, {2}, failures=failures)
            self.assertEqual(len(failures), 2)
            with self.assertRaises(ValueError):
                MODULE.audit_affinities(Path(directory), {0, 1}, {2})


if __name__ == "__main__":
    unittest.main()
