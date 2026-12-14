#!/usr/bin/env python3
"""Turn `benchmark_treersi_sketch` records into the #1753 Markdown tables.

Usage::

    python3 benchmarks/rust/treersi_sketch_tables.py [CLEAN.log INST.log ...] \
        [--phase-chi 4096]

With no positional arguments, the script reads the committed raw job logs in
`benchmarks/results/raw/2026-12-13-treersi-sketch-1753/` inside this repository.
Every input is a record file written by `benchmark_treersi_sketch --output`.
Records from a build without `treersi-phase-timing` give the clean
`rsi_total` columns; records from a build with it give the instrumented total
and the phase columns (`record=rsi_phases`). A cell measured more than once
keeps its last record. Cells are printed in the harness order: dtype, threads,
chi. Missing values print as an em dash.

Files written by `slurm/cell.sbatch` also hold `record=job_env phase=start`
and `phase=end` lines; their fields are attached to every record of the same
file and printed as the per-row metadata table (one line per cell and build).
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path

DTYPE_ORDER = {"f64": 0, "c64": 1}
DASH = "—"
DEFAULT_RAW_DIR = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "raw"
    / "2026-12-13-treersi-sketch-1753"
)


def default_logs(raw_dir: Path = DEFAULT_RAW_DIR) -> list[Path]:
    """Return committed raw job logs in deterministic numeric job-ID order."""

    def job_sort_key(path: Path) -> tuple[int, str]:
        match = re.search(r"job-(\d+)-", path.name)
        return (int(match.group(1)) if match else sys.maxsize, path.name)

    logs = sorted(raw_dir.glob("job-*.log"), key=job_sort_key)
    if not logs:
        raise FileNotFoundError(f"no job-*.log files found in {raw_dir}")
    return logs


def parse_line(line: str) -> dict[str, str] | None:
    """Parse one `key=value` record line; return None for other lines."""
    line = line.strip()
    if not line.startswith("record="):
        return None
    fields: dict[str, str] = {}
    for token in shlex.split(line):
        key, sep, value = token.partition("=")
        if sep:
            fields[key] = value
    return fields


def is_phase_build(record: dict[str, str]) -> bool:
    """Whether the record comes from a `treersi-phase-timing` build."""
    return "treersi-phase-timing" in record.get("features", "").split(",")


def load(paths: list[Path]) -> dict[str, dict[tuple, dict[str, str]]]:
    """Index records by kind and (dtype, threads, chi)."""
    tables: dict[str, dict[tuple, dict[str, str]]] = {
        "clean_total": {},
        "inst_total": {},
        "phases": {},
        "edge": {},
    }
    for path in paths:
        records = [
            record
            for record in map(parse_line, path.read_text(encoding="utf-8").splitlines())
            if record is not None
        ]
        env: dict[str, dict[str, str]] = {
            record["phase"]: record
            for record in records
            if record["record"] == "job_env" and "phase" in record
        }
        for record in records:
            if record.get("backend", "cpu") != "cpu":
                continue
            kind = record["record"]
            if kind in ("config", "job_env", "done"):
                continue
            record["_env"] = env  # type: ignore[assignment]
            key = (record["dtype"], int(record["threads"]), int(record["chi"]))
            if kind == "rsi_total":
                slot = "inst_total" if is_phase_build(record) else "clean_total"
                tables[slot][key] = record
            elif kind == "rsi_phases":
                tables["phases"][key] = record
            elif kind == "edge_components" and not is_phase_build(record):
                tables["edge"][key] = record
    return tables


def sort_key(key: tuple) -> tuple:
    dtype, threads, chi = key
    return (DTYPE_ORDER.get(dtype, 99), threads, chi)


def num(record: dict[str, str] | None, field: str, digits: int) -> str:
    if record is None or field not in record:
        return DASH
    return f"{float(record[field]):.{digits}f}"


def pct(record: dict[str, str] | None, field: str) -> str:
    value = num(record, field, 2)
    return value if value == DASH else f"**{value}%**"


def total_cell(record: dict[str, str] | None) -> str:
    if record is None:
        return DASH
    return (
        f"{float(record['median_s']):.4f} "
        f"({float(record['min_s']):.4f}..{float(record['max_s']):.4f})"
    )


def overhead(clean: dict[str, str] | None, inst: dict[str, str] | None) -> str:
    if clean is None or inst is None:
        return DASH
    ratio = float(inst["median_s"]) / float(clean["median_s"]) - 1.0
    return f"{100.0 * ratio:+.2f}%"


def clock(record: dict[str, str] | None) -> str:
    if record is None or "freq_khz_busiest_median" not in record:
        return DASH
    return (
        f"{record['freq_khz_busiest_min']}..{record['freq_khz_busiest_max']}"
    )


def matrix_table(tables: dict[str, dict[tuple, dict[str, str]]]) -> str:
    keys = sorted(
        set().union(*(table.keys() for table in tables.values())), key=sort_key
    )
    header = (
        "| dtype | threads | `chi_max` | `k` | reps (clean/inst) "
        "| Clean Total RSI (s, median (min..max)) | Inst Total RSI (s) | Overhead "
        "| Sketch (s) | **Sketch (%)** (min..max) | `to_probe` (s) | `diag_probe` (s) "
        "| Row-ID (s) | **Row-ID (%)** | All Dense Contractions (%) "
        "| Edge Sketch (s) | Edge Row-ID (s) | busiest-core kHz (clean) |"
    )
    lines = [header, "|---|" + "---:|" * 17]
    for key in keys:
        clean = tables["clean_total"].get(key)
        inst = tables["inst_total"].get(key)
        phases = tables["phases"].get(key)
        edge = tables["edge"].get(key)
        any_record = clean or inst or phases or edge
        k = any_record.get("k", DASH) if any_record else DASH
        reps = f"{(clean or {}).get('reps', DASH)}/{(inst or {}).get('reps', DASH)}"
        sketch_pct = pct(phases, "sketch_pct_median")
        if phases is not None and sketch_pct != DASH:
            sketch_pct += (
                f" ({float(phases['sketch_pct_min']):.2f}.."
                f"{float(phases['sketch_pct_max']):.2f})"
            )
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{key[0]}`",
                    str(key[1]),
                    str(key[2]),
                    k,
                    reps,
                    total_cell(clean),
                    total_cell(inst),
                    overhead(clean, inst),
                    num(phases, "sketch_s", 4),
                    sketch_pct,
                    num(phases, "to_probe_s", 4),
                    num(phases, "diag_probe_s", 4),
                    num(phases, "row_id_s", 4),
                    pct(phases, "row_id_pct_median"),
                    num(phases, "dense_contractions_pct", 2),
                    num(edge, "sketch_edge_s", 6),
                    num(edge, "row_id_s", 6),
                    clock(clean),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


PHASE_COLUMNS = [
    ("setup_s", "Setup"),
    ("sketch_s", "Sketch"),
    ("to_probe_s", "`to_probe`"),
    ("diag_probe_s", "`diag_probe`"),
    ("exact_s", "Exact"),
    ("candidate_s", "Candidate"),
    ("local_matmul_s", "Local MatMul"),
    ("hadamard_s", "Hadamard"),
    ("row_id_s", "Row-ID"),
    ("gather_s", "Gather"),
    ("publish_s", "Publish"),
    ("unattributed_s", "Unattributed"),
]


def phase_table(tables: dict[str, dict[tuple, dict[str, str]]], chi: int) -> str:
    header = (
        "| dtype | threads | Total (s) | "
        + " | ".join(f"{title} (s)" for _, title in PHASE_COLUMNS)
        + " |"
    )
    lines = [header, "|---|" + "---:|" * (len(PHASE_COLUMNS) + 2)]
    for key in sorted(tables["phases"], key=sort_key):
        if key[2] != chi:
            continue
        record = tables["phases"][key]
        lines.append(
            f"| `{key[0]}` | {key[1]} | {float(record['total_median_s']):.2f} | "
            + " | ".join(num(record, field, 2) for field, _ in PHASE_COLUMNS)
            + " |"
        )
    return "\n".join(lines)


HOME_PATH = re.compile(r"/(?:home|Users)/[^/\s]+/")


def tilde(text: str) -> str:
    """Collapse home-directory prefixes to `~/` so no user path is published."""
    return HOME_PATH.sub("~/", text)


def env_value(env: dict, phase: str, field: str) -> str:
    return env.get(phase, {}).get(field, DASH)


def metadata_table(tables: dict[str, dict[tuple, dict[str, str]]]) -> str:
    """One line per cell and build: when, where and how the row was measured."""
    header = (
        "| dtype | threads | `chi_max` | build | job | start (Asia/Tokyo) | end (Asia/Tokyo) "
        "| host | `nproc` | governor | BIOS CPB | SMT | one-core-load kHz start "
        "| one-core-load kHz end | busiest-core kHz during runs (min/median/max) "
        "| warmup/reps | rustc | commit | squeue at submit | command |"
    )
    lines = [header, "|---|---:|---:|---|---:|" + "---|" * 15]
    rows = [("clean", tables["clean_total"]), ("phases", tables["inst_total"])]
    keys = sorted(set().union(*(table.keys() for _, table in rows)), key=sort_key)
    for key in keys:
        for build, table in rows:
            record = table.get(key)
            if record is None:
                continue
            env = record.get("_env") or {}
            busiest = DASH
            if "freq_khz_busiest_median" in record:
                busiest = (
                    f"{record['freq_khz_busiest_min']}/"
                    f"{record['freq_khz_busiest_median']}/"
                    f"{record['freq_khz_busiest_max']}"
                )
            smt = env_value(env, "start", "smt_control")
            if smt == DASH:
                smt = record.get("smt_control", DASH)
            commit = record.get("commit", DASH)
            cells = [
                f"`{key[0]}`",
                str(key[1]),
                str(key[2]),
                build,
                env_value(env, "start", "job_id"),
                env_value(env, "start", "wall_clock"),
                env_value(env, "end", "wall_clock"),
                f"`{record.get('host', DASH)}`",
                record.get("nproc", DASH),
                record.get("governor", DASH),
                env_value(env, "start", "bios_cpb"),
                f"`{smt}`",
                env_value(env, "start", "one_core_load_khz"),
                env_value(env, "end", "one_core_load_khz"),
                busiest,
                f"{record.get('warmup', DASH)}/{record.get('reps', DASH)}",
                f"`{record.get('rustc', DASH)}`",
                f"`{commit[:12]}`" + (" (dirty)" if record.get("dirty") == "true" else ""),
                f"`{env_value(env, 'start', 'submit_squeue')}`",
                f"`{tilde(record.get('command', DASH))}`",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "logs",
        nargs="*",
        type=Path,
        help="Record files to tabulate (default: committed raw logs in benchmarks/results/raw/2026-12-13-treersi-sketch-1753/).",
    )
    parser.add_argument("--phase-chi", type=int, default=4096)
    args = parser.parse_args(argv)
    logs = args.logs if args.logs else default_logs()
    tables = load(logs)
    print(matrix_table(tables))
    print()
    print(phase_table(tables, args.phase_chi))
    print()
    print(metadata_table(tables))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
