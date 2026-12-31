"""report.py accepts the committed log and refuses copies of it with one line changed.

Run in this directory: python3 -m unittest test_report
"""
import contextlib
import gzip
import io
import tempfile
import unittest
from pathlib import Path

import report

HERE = Path(__file__).parent
LOG = gzip.decompress((HERE / "run.log.gz").read_bytes()).decode()
LINES = LOG.splitlines(keepends=True)
SAMPLE = "  binary chi 128 N 100000 threads 1 rep 1 flat_wide wall "
SUMMARY = "SUMMARY spread64 chi 16 N 10000 threads 4 "


def run(log):
    """Exit code, printed report and written table of report.py on `log`."""
    with tempfile.TemporaryDirectory() as directory:
        path, table = Path(directory, "run.log"), Path(directory, "results.csv")
        path.write_text(log)
        printed = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(printed):
            try:
                report.report(path, table)
            except SystemExit as stop:
                code = stop.code
        return code, printed.getvalue(), table.read_text() if table.exists() else None


def changed(start, change):
    """The log with its first line that begins with `start` replaced by `change(line)`."""
    index = next(i for i, line in enumerate(LINES) if line.startswith(start))
    return "".join([*LINES[:index], change(LINES[index]), *LINES[index + 1 :]])


class ReportTest(unittest.TestCase):
    def assert_refused(self, log, reason):
        code, printed, table = run(log)
        self.assertEqual(code, 1, printed[:200])
        self.assertIn("INCONCLUSIVE", printed)
        self.assertIn(reason, printed)
        self.assertIsNone(table)

    def test_committed_log_gives_the_committed_results(self):
        code, printed, table = run(LOG)
        committed = (HERE / "results.md").read_text()
        self.assertEqual(code, 0)
        self.assertEqual(printed, committed[committed.index("Verdict: ") :])
        self.assertEqual(table, (HERE / "results.csv").read_text())

    def test_repeated_repetition_in_place_of_another(self):
        self.assert_refused(changed(SAMPLE, lambda line: line.replace("rep 1", "rep 0")), "1 sample groups")

    def test_additional_repetition(self):
        self.assert_refused(changed(SAMPLE, lambda line: line * 2), "1 sample groups")

    def test_missing_repetition(self):
        self.assert_refused(changed(SAMPLE, lambda _: ""), "1 sample groups")

    def test_wrong_point_count(self):
        self.assert_refused(changed(SAMPLE, lambda line: line.replace("N 100000", "N 10000")), "1 sample groups")

    def test_wrong_point_count_in_a_summary(self):
        self.assert_refused(changed(SUMMARY, lambda line: line.replace("N 10000", "N 1000")), "value summaries")

    def test_unregistered_case(self):
        self.assert_refused(changed(SAMPLE, lambda line: line + line.replace("chi 128", "chi 32")), "1 sample groups")

    def test_sample_outside_its_process(self):
        sample = next(line for line in LINES if line.startswith(SAMPLE))
        self.assert_refused(changed("STATE ", lambda line: line + sample), "1 sample lines")

    def test_unreadable_sample(self):
        self.assert_refused(changed(SAMPLE, lambda line: line + line.replace("wall ", "wall -")), "1 sample lines")

    def test_missing_state_record(self):
        self.assert_refused(changed("STATE cand", lambda _: ""), "119 STATE and 120 END")

    def test_missing_end_record(self):
        self.assert_refused(changed("END cand", lambda _: ""), "120 STATE and 119 END")

    def test_missing_last_line(self):
        self.assert_refused(changed("COMPLETE", lambda _: ""), "no COMPLETE line")


if __name__ == "__main__":
    unittest.main()
