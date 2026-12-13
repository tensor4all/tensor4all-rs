#!/usr/bin/env python3
"""Tests for treersi_sketch_tables.py (run: python3 -m unittest from this directory)."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import treersi_sketch_tables as tables

ENV = 'host=h cpu_model="AMD X" command="bench --chis 4096"'
CLEAN = (
    "record=rsi_total backend=cpu threads=1 dtype=f64 chi=4096 d=2 nodes=28 k=2053 "
    "warmup=1 reps=3 median_s=10.0 min_s=9.0 max_s=11.0 freq_khz_busiest_min=2964000 "
    f"freq_khz_busiest_median=2970000 freq_khz_busiest_max=2979000 features=none {ENV}"
)
INST_TOTAL = (
    "record=rsi_total backend=cpu threads=1 dtype=f64 chi=4096 d=2 nodes=28 k=2053 "
    f"warmup=1 reps=3 median_s=10.1 min_s=10.0 max_s=10.2 features=treersi-phase-timing {ENV}"
)
PHASES = (
    "record=rsi_phases backend=cpu threads=1 dtype=f64 chi=4096 d=2 nodes=28 k=2053 "
    "warmup=1 reps=3 setup_s=0.1 sketch_s=0.75 to_probe_s=0.5 diag_probe_s=0.1 exact_s=0.2 "
    "candidate_s=1.0 local_matmul_s=1.0 hadamard_s=0.1 row_id_s=6.8 gather_s=0.05 "
    "publish_s=0.01 total_median_s=10.1 sketch_pct_median=7.43 sketch_pct_min=7.40 "
    "sketch_pct_max=7.50 row_id_pct_median=67.33 row_id_pct_min=67.0 row_id_pct_max=67.5 "
    "dense_contractions_pct=29.21 unattributed_s=0.09 "
    f"features=treersi-phase-timing {ENV}"
)


class TablesTest(unittest.TestCase):
    def test_parse_line_keeps_quoted_values(self):
        record = tables.parse_line(CLEAN)
        self.assertEqual(record["cpu_model"], "AMD X")
        self.assertEqual(record["command"], "bench --chis 4096")
        self.assertIsNone(tables.parse_line("not a record"))

    def test_clean_and_instrumented_records_join_into_one_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.log"
            inst = Path(tmp) / "inst.log"
            clean.write_text(CLEAN + "\n", encoding="utf-8")
            inst.write_text(INST_TOTAL + "\n" + PHASES + "\n", encoding="utf-8")
            loaded = tables.load([clean, inst])
        matrix = tables.matrix_table(loaded).splitlines()
        self.assertEqual(len(matrix), 3)
        row = matrix[2]
        self.assertIn("| `f64` | 1 | 4096 | 2053 | 3/3 |", row)
        self.assertIn("10.0000 (9.0000..11.0000)", row)
        self.assertIn("+1.00%", row)
        self.assertIn("**7.43%** (7.40..7.50)", row)
        self.assertIn("**67.33%**", row)
        self.assertIn("2964000..2979000", row)
        phase = tables.phase_table(loaded, 4096).splitlines()
        self.assertEqual(
            phase[2],
            "| `f64` | 1 | 10.10 | 0.10 | 0.75 | 0.50 | 0.10 | 0.20 | 1.00 | 1.00 "
            "| 0.10 | 6.80 | 0.05 | 0.01 | 0.09 |",
        )

    def test_job_env_lines_become_per_row_metadata(self):
        start = (
            "record=job_env phase=start job_id=101 build=clean "
            "wall_clock=2026-12-13T18:00:00+09:00 host=h nproc=16 bios_cpb=Disabled "
            "smt_control=notsupported one_core_load_khz=cpu0:2990000,2991000,2992000 "
            'submit_squeue="at=x node=idle jobs=none file=s.squeue"'
        )
        end = (
            "record=job_env phase=end job_id=101 build=clean "
            "wall_clock=2026-12-13T18:30:00+09:00 "
            "one_core_load_khz=cpu0:2980000,2981000,2982000"
        )
        clean = CLEAN.replace(
            'command="bench --chis 4096"',
            'command="/home/someone/work/bench --chis 4096" nproc=16 governor=performance '
            'rustc="rustc 1.100.0" commit=0123456789abcdef dirty=false',
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "job-101-clean.log"
            log.write_text("\n".join([start, clean, end]) + "\n", encoding="utf-8")
            loaded = tables.load([log])
        meta = tables.metadata_table(loaded).splitlines()
        self.assertEqual(len(meta), 3)
        row = meta[2]
        self.assertIn("| `f64` | 1 | 4096 | clean | 101 |", row)
        self.assertIn("2026-12-13T18:00:00+09:00 | 2026-12-13T18:30:00+09:00", row)
        self.assertIn("| Disabled | `notsupported` |", row)
        self.assertIn("cpu0:2990000,2991000,2992000 | cpu0:2980000,2981000,2982000", row)
        self.assertIn("2964000/2970000/2979000", row)
        self.assertIn("| 1/3 |", row)
        self.assertIn("`0123456789ab`", row)
        self.assertIn("node=idle", row)
        self.assertIn("`~/work/bench --chis 4096`", row)
        self.assertNotIn("/home/", row)

    def test_default_committed_logs_regenerate_results_tables_verbatim(self):
        results_md = (
            Path(__file__).resolve().parents[1]
            / "results"
            / "2026-12-13-treersi-sketch-1753.md"
        )
        blocks: list[str] = []
        current: list[str] = []
        for line in results_md.read_text(encoding="utf-8").splitlines():
            if line.startswith("|"):
                current.append(line)
            elif current:
                blocks.append("\n".join(current))
                current = []
        if current:
            blocks.append("\n".join(current))
        self.assertEqual(len(blocks), 3)
        expected = "\n\n".join(blocks) + "\n"

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = tables.main([])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue(), expected)


if __name__ == "__main__":
    unittest.main()
