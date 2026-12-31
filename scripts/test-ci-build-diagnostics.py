#!/usr/bin/env python3
"""Check diagnostic timing boundaries and propagation of build failures."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BuildDiagnosticsTests(unittest.TestCase):
    def test_failure_and_build_boundary_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "probe", "--", sys.executable, "-c",
                       "print('Fresh dependency v1'); print('Compiling workspace v1'); "
                       "print('Finished release target(s) in 1s'); "
                       "print('--crate-name book_tests --extern core=/exact/core.rlib'); "
                       "raise SystemExit(7)"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 7)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertEqual(summary["returncode"], 7)
            self.assertEqual(summary["compiled"], ["Compiling workspace v1"])
            self.assertEqual(summary["fresh"], ["Fresh dependency v1"])
            self.assertAlmostEqual(summary["elapsed_seconds"],
                                   summary["build_finished_seconds"] + summary["post_build_seconds"])
            self.assertIn("--extern core=/exact/core.rlib", (Path(directory) / "probe.log").read_text())

    def test_missing_build_marker_and_bounded_fingerprint_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "probe", "--", sys.executable, "-c",
                       "[print(f'fingerprint diagnostic {i}') for i in range(80)]"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertIsNone(summary["build_finished_seconds"])
            self.assertIsNone(summary["post_build_seconds"])
            self.assertEqual(len(summary["fingerprints_first_60"]), 60)
            self.assertIn("fingerprint diagnostic 79", (Path(directory) / "probe.log").read_text())
    def test_suite_budget_is_recorded_and_fails_the_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--budget-seconds", "300", "probe", "--", sys.executable, "-c",
                       "print('Summary [ 400.0s] 3 tests run: 3 passed')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("400.0s", result.stderr)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertEqual(summary["suite_seconds"], 400.0)
            self.assertEqual(summary["budget_seconds"], 300.0)
            self.assertTrue(summary["budget_exceeded"])

    def test_suite_budget_accepts_a_fast_suite_and_an_unreached_budget(self):
        for extra, expected in ((["--budget-seconds", "300"], 0), ([], 0)):
            with tempfile.TemporaryDirectory() as directory:
                command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                           *extra, "probe", "--", sys.executable, "-c",
                           "print('Summary [  79.365s] 3 tests run: 3 passed')"]
                result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected)
                summary = json.loads((Path(directory) / "probe.json").read_text())
                self.assertEqual(summary["suite_seconds"], 79.365)
                self.assertFalse(summary["budget_exceeded"])

    def test_suite_budget_reports_a_missing_summary_and_keeps_a_child_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--budget-seconds", "300", "probe", "--", sys.executable, "-c",
                       "print('no suite summary here')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("no nextest summary line", result.stderr)

        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--budget-seconds", "300", "probe", "--", sys.executable, "-c",
                       "print('Summary [ 400.0s] 1 test run: 0 passed'); raise SystemExit(7)"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 7)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertTrue(summary["budget_exceeded"])


    def test_compile_budget_is_recorded_and_fails_the_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--compile-budget-seconds", "0", "probe", "--", sys.executable, "-c",
                       "print('Fresh dependency v1'); "
                       "print('Finished release target(s) in 1s'); "
                       "print('Summary [  10.0s] 1 test run: 1 passed')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("above its 0s budget", result.stderr)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertGreater(summary["build_finished_seconds"], 0.0)
            self.assertEqual(summary["compile_budget_seconds"], 0.0)
            self.assertTrue(summary["compile_budget_exceeded"])
            self.assertFalse(summary["compile_budget_advisory"])

    def test_compile_budget_is_advisory_on_a_cold_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--compile-budget-seconds", "0", "probe", "--", sys.executable, "-c",
                       "print('Compiling dependency v1'); "
                       "print('Finished release target(s) in 1s'); "
                       "print('Summary [  10.0s] 1 test run: 1 passed')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("warning:", result.stderr)
            self.assertIn("cold cache", result.stderr)
            self.assertNotIn("error: the build took", result.stderr)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertTrue(summary["compile_budget_exceeded"])
            self.assertTrue(summary["compile_budget_advisory"])
            self.assertEqual(summary["compile_budget_advisory_reasons"],
                             ["cold cache (no Fresh lines)"])

    def test_compile_budget_is_advisory_when_cargo_lock_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--compile-budget-seconds", "0", "--cargo-lock-changed", "probe", "--",
                       sys.executable, "-c",
                       "print('Fresh dependency v1'); "
                       "print('Finished release target(s) in 1s'); "
                       "print('Summary [  10.0s] 1 test run: 1 passed')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("warning:", result.stderr)
            self.assertIn("Cargo.lock changed", result.stderr)
            self.assertNotIn("error: the build took", result.stderr)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertTrue(summary["compile_budget_exceeded"])
            self.assertTrue(summary["compile_budget_advisory"])
            self.assertEqual(summary["compile_budget_advisory_reasons"],
                             ["Cargo.lock changed from the base revision"])
            self.assertTrue(summary["cargo_lock_changed"])

    def test_compile_budget_accepts_a_fast_build_and_an_unreached_budget(self):
        for extra, expected in ((["--compile-budget-seconds", "300"], 0), ([], 0)):
            with tempfile.TemporaryDirectory() as directory:
                command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                           *extra, "probe", "--", sys.executable, "-c",
                           "print('Finished release target(s) in 1s')"]
                result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected)
                summary = json.loads((Path(directory) / "probe.json").read_text())
                self.assertGreater(summary["build_finished_seconds"], 0.0)
                self.assertFalse(summary["compile_budget_exceeded"])
                if extra:
                    self.assertEqual(summary["compile_budget_seconds"], 300.0)
                else:
                    self.assertIsNone(summary["compile_budget_seconds"])

    def test_compile_budget_reports_a_missing_marker_and_keeps_a_child_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--compile-budget-seconds", "300", "probe", "--", sys.executable, "-c",
                       "print('no build marker here')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("no Cargo Finished line", result.stderr)

        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--compile-budget-seconds", "0", "probe", "--", sys.executable, "-c",
                       "print('Finished release target(s) in 1s'); raise SystemExit(7)"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 7)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertTrue(summary["compile_budget_exceeded"])

    def test_test_limit_prints_slowest_and_accepts_a_written_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--test-limit-seconds", "2", "--slow-test-reason",
                       "pkg::integration slow_ok=needs a large fixture", "probe", "--",
                       sys.executable, "-c",
                       "print('        PASS [   0.100s] (1/4) pkg::integration fast_a'); "
                       "print('        PASS [   3.000s] ( 2/ 4) pkg::integration slow_ok'); "
                       "print('        PASS [   1.500s] (3/4) pkg::integration medium'); "
                       "print('        PASS [   0.200s] (4/4) pkg::integration fast_b')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Ten slowest tests (limit 2s, hard fail above 4s):", result.stdout)
            self.assertIn("3.000s  pkg::integration slow_ok  [reason: needs a large fixture]",
                          result.stdout)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertEqual(summary["slowest_tests"][0],
                             {"test": "pkg::integration slow_ok", "seconds": 3.0})
            self.assertEqual(summary["slow_test_reasons"],
                             {"pkg::integration slow_ok": "needs a large fixture"})

    def test_test_limit_reads_retry_flaky_and_leak_fail_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--test-limit-seconds", "2", "probe", "--",
                       sys.executable, "-c",
                       "print('  TRY 1 FAIL [   0.500s] (───) pkg::integration flaky_case'); "
                       "print('  TRY 2 PASS [   0.600s] (1/3) pkg::integration flaky_case'); "
                       "print('   FLAKY 2/3 [   0.600s] (1/3) pkg::integration flaky_case'); "
                       "print('        LEAK-FAIL [   1.500s] (2/3) pkg::integration leaked_case'); "
                       "print('        PASS [   0.100s] (3/3) pkg::integration fast')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertEqual(
                summary["slowest_tests"],
                [{"test": "pkg::integration leaked_case", "seconds": 1.5},
                 {"test": "pkg::integration flaky_case", "seconds": 0.6},
                 {"test": "pkg::integration fast", "seconds": 0.1}])

    def test_test_limit_fails_above_twice_the_limit_and_without_a_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--test-limit-seconds", "2", "--slow-test-reason",
                       "pkg::integration too_slow=a written reason does not lift the hard limit",
                       "probe", "--", sys.executable, "-c",
                       "print('        PASS [   4.500s] (1/3) pkg::integration too_slow'); "
                       "print('        PASS [   2.500s] (2/3) pkg::integration unexplained'); "
                       "print('        PASS [   0.100s] (3/3) pkg::integration fast')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Ten slowest tests", result.stdout)
            self.assertIn("above twice the 2s per-test limit (4s)", result.stderr)
            self.assertIn("pkg::integration unexplained took 2.500s, above the 2s per-test "
                          "limit with no written reason", result.stderr)
            summary = json.loads((Path(directory) / "probe.json").read_text())
            self.assertEqual(summary["hard_limit_violations"],
                             [{"test": "pkg::integration too_slow", "seconds": 4.5}])
            self.assertEqual(summary["unexplained_slow"],
                             [{"test": "pkg::integration unexplained", "seconds": 2.5}])

    def test_test_limit_requires_nextest_result_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).with_name("ci-build-diagnostics.py")),
                       "--test-limit-seconds", "2", "probe", "--", sys.executable, "-c",
                       "print('no test result lines here')"]
            result = subprocess.run(command, env={**os.environ, "CI_BUILD_DIAGNOSTICS": directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("no nextest test lines", result.stderr)


if __name__ == "__main__":
    unittest.main()
