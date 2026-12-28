#!/usr/bin/env python3
"""Paired release-mode microbenchmark for issue #1830 (PR #1861).

Builds `thin-svd-slice` (--base, default origin/main) and
`householder-truncated-svd` (--head, default HEAD) from `git archive` using the
same public-API harness (`truncated_svd.rs`), verifies 1-thread execution and
cross-arm numerical parity on every cell, runs alternating paired passes, checks
the predeclared gates of `protocol.md`, and generates `README.md` and CSV
evidence files in this directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
from pathlib import Path
from statistics import median
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_WORK = ROOT / "target" / "issue-1830"
EXAMPLE_REL = Path("crates/tensor4all-core/examples/issue1830_truncated_svd.rs")

DTYPES = ("f64", "c64")
NS = (32, 64, 128)
ORIENTS = ("tall", "wide")
RATIOS = (2, 4, 8)
R_FRACS = (0.25, 0.5, 0.75, 1.0)

SINGLE_THREAD_ENV = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def run_text(cmd: list[str], **kwargs) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True, **kwargs).stdout


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def host_description() -> str:
    brand = ""
    try:
        brand = run_text(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    except (OSError, subprocess.CalledProcessError):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    brand = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    cores = os.cpu_count()
    parts = [p for p in (brand, f"logical_cpus={cores}" if cores else "", platform.platform(), platform.machine()) if p]
    return "\n".join(parts) + "\n"


def parse_cpu_list(spec: str) -> list[int]:
    cpus: list[int] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            lo, hi = item.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(item))
    return sorted(set(cpus))


def read_proc_stat(cpus: list[int]) -> dict[int, tuple[int, int]]:
    snap: dict[int, tuple[int, int]] = {}
    stat_path = Path("/proc/stat")
    if not stat_path.is_file():
        return snap
    wanted = {f"cpu{c}": c for c in cpus}
    for line in stat_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and parts[0] in wanted:
            nums = [int(x) for x in parts[1:]]
            idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
            total = sum(nums)
            snap[wanted[parts[0]]] = (total - idle, total)
    return snap


def sample_foreign_busy(cpus: list[int], seconds: float = 0.5) -> dict[int, float]:
    if not cpus or not Path("/proc/stat").is_file():
        return {}
    before = read_proc_stat(cpus)
    time.sleep(seconds)
    after = read_proc_stat(cpus)
    busy: dict[int, float] = {}
    for cpu in cpus:
        if cpu in before and cpu in after:
            db = after[cpu][0] - before[cpu][0]
            dt = after[cpu][1] - before[cpu][1]
            busy[cpu] = (db / dt) if dt > 0 else 0.0
    return busy


def loadavg_tuple() -> tuple[float, float, float] | None:
    try:
        return os.getloadavg()
    except OSError:
        return None


def prepare_tree(rev_sha: str, arm_dir: Path, harness_src: str) -> None:
    shutil.rmtree(arm_dir, ignore_errors=True)
    arm_dir.mkdir(parents=True, exist_ok=True)
    tar_path = arm_dir.parent / f"{arm_dir.name}.tar"
    subprocess.run(["git", "-C", str(ROOT), "archive", "-o", str(tar_path), rev_sha], check=True)
    subprocess.run(["tar", "-xf", str(tar_path), "-C", str(arm_dir)], check=True)
    tar_path.unlink()
    example_dest = arm_dir / EXAMPLE_REL
    example_dest.parent.mkdir(parents=True, exist_ok=True)
    example_dest.write_text(harness_src, encoding="utf-8")


def build_arm(arm_dir: Path, target_dir: Path, out_bin: Path, jobs: int) -> None:
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--jobs",
            str(jobs),
            "--target-dir",
            str(target_dir),
            "-p",
            "tensor4all-core",
            "--example",
            "issue1830_truncated_svd",
        ],
        cwd=arm_dir,
        check=True,
    )
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target_dir / "release" / "examples" / "issue1830_truncated_svd", out_bin)


def parse_cell_line(line: str) -> dict[str, float | int | str]:
    fields = line.strip().split(",")
    if len(fields) != 19:
        raise ValueError(f"unexpected harness output ({len(fields)} fields): {line!r}")
    return {
        "dtype": fields[0],
        "orient": fields[1],
        "n": int(fields[2]),
        "ratio": int(fields[3]),
        "rows": int(fields[4]),
        "cols": int(fields[5]),
        "r": int(fields[6]),
        "iters": int(fields[7]),
        "median_us": float(fields[8]),
        "sigma_0": float(fields[9]),
        "sv_weighted": float(fields[10]),
        "input_norm": float(fields[11]),
        "sum_re": float(fields[12]),
        "sum_im": float(fields[13]),
        "sum_sq": float(fields[14]),
        "max_abs": float(fields[15]),
        "pos_weighted_re": float(fields[16]),
        "pos_weighted_im": float(fields[17]),
        "rel_frob_err": float(fields[18]),
    }


def check_parity(base: dict, cand: dict) -> None:
    cell_id = f"{base['dtype']} {base['orient']} n={base['n']} ratio={base['ratio']} r={base['r']}"
    if base["rank_r"] != cand["rank_r"]:
        raise AssertionError(f"{cell_id}: rank mismatch {base['rank_r']} vs {cand['rank_r']}")
    r = int(base["r"])
    rows = int(base["rows"])
    cols = int(base["cols"])
    sigma_0 = max(float(base["sigma_0"]), 1e-300)
    norm = max(float(base["input_norm"]), 1e-300)

    sv_tol = 1e-11 * r * (r + 1) * sigma_0
    if abs(float(cand["sv_weighted"]) - float(base["sv_weighted"])) > sv_tol:
        raise AssertionError(
            f"{cell_id}: weighted singular-value sum mismatch "
            f"{cand['sv_weighted']} vs {base['sv_weighted']} (tol {sv_tol:e})"
        )

    elem_count = math.sqrt(rows * cols)
    sum_diff = math.hypot(
        float(cand["sum_re"]) - float(base["sum_re"]),
        float(cand["sum_im"]) - float(base["sum_im"]),
    )
    if sum_diff > 1e-10 * elem_count * norm:
        raise AssertionError(f"{cell_id}: sum mismatch {sum_diff:e}")

    if abs(float(cand["sum_sq"]) - float(base["sum_sq"])) > 1e-10 * (norm * norm):
        raise AssertionError(
            f"{cell_id}: sum_sq mismatch {cand['sum_sq']} vs {base['sum_sq']}"
        )

    if abs(float(cand["max_abs"]) - float(base["max_abs"])) > 1e-10 * norm:
        raise AssertionError(
            f"{cell_id}: max_abs mismatch {cand['max_abs']} vs {base['max_abs']}"
        )

    max_weight = float((rows) + (cols) * (rows + 1))
    pos_diff = math.hypot(
        float(cand["pos_weighted_re"]) - float(base["pos_weighted_re"]),
        float(cand["pos_weighted_im"]) - float(base["pos_weighted_im"]),
    )
    if pos_diff > 1e-10 * elem_count * max_weight * norm:
        raise AssertionError(f"{cell_id}: pos_weighted mismatch {pos_diff:e}")

    if abs(float(cand["rel_frob_err"]) - float(base["rel_frob_err"])) > 1e-10:
        raise AssertionError(
            f"{cell_id}: rel_frob_err mismatch {cand['rel_frob_err']} vs {base['rel_frob_err']}"
        )


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def render_readme(
    summary_rows: list[dict],
    revs: dict[str, str],
    bin_hashes: dict[str, str],
    guard: dict,
    gates: dict,
    args: argparse.Namespace,
) -> str:
    lines: list[str] = [
        "# Rectangular truncated SVD: Householder backtransform on kept vectors (#1830)",
        "",
        "Release-mode 1-thread scaling comparison within the same library (`tensor4all-core`)",
        "between `thin-svd-slice` (full thin SVD followed by leading-`r` slice) and",
        "`householder-truncated-svd` (`householder_qr` -> `svd(R)` -> `apply_q_left` on the",
        "`r` kept singular vectors only), following the predeclared [protocol](protocol.md).",
        "",
        "## Revisions and environment",
        "",
        f"- **`thin-svd-slice` (base)**: `{revs['base']}` (`binary sha256: {bin_hashes['base']}`)",
        f"- **`householder-truncated-svd` (candidate)**: `{revs['candidate']}` (`binary sha256: {bin_hashes['candidate']}`)",
        f"- **Route**: `{args.route}` (`factorize_on_session` with 1-thread `CpuBackend`)",
        f"- **Schedule**: `{args.passes}` alternating passes per cell, `{args.reps}` timed rounds per process after 1 warm-up round and 20 ms prime (plus 1.0 s initial suite prime)",
        f"- **CPU pinning**: `{args.cpu or 'unpinned'}`",
        f"- **Load average (before -> after)**: `{guard['load_before']}` -> `{guard['load_after']}`",
        f"- **Host**: see [`host.txt`](host.txt) and [`rustc.txt`](rustc.txt); raw observations in [`raw_samples.csv`](raw_samples.csv) and [`summary.csv`](summary.csv)",
        "",
        "## Parity and gate summary",
        "",
        f"- **Host validity**: `{guard['verdict']}`"
        + (
            f" (pinned-core idle check before={guard['busy_before']}, after={guard['busy_after']})"
            if guard["busy_before"]
            else ""
        ),
        "- **Numerical comparison**: all 144 cells compared `householder-truncated-svd` against",
        "  `thin-svd-slice` outside the timer on retained `rank`, index-weighted singular values,",
        "  reconstructed matrix `sum`, `sum_sq` (`||A_r||_F^2`), `max_abs`, transpose-sensitive",
        "  position-weighted sum `sum_{i,j} ((i + 1) + (j + 1) * (rows + 1)) * A_r[i, j]`, and",
        "  `||A_r - A||_F / ||A||_F` (`<= 1e-12` at `r / n = 1.0`).",
        f"  Max cross-arm relative Frobenius difference: `{gates['max_rel_err_diff']:.3e}`;",
        f"  max `r / n = 1.0` reconstruction residual: `{gates['max_full_rank_err']:.3e}`.",
    ]
    for dtype in DTYPES:
        g = gates["by_dtype"][dtype]
        lines.append(
            f"- **`{dtype}` aggregate**: `r / n <= 0.5` median speedup `{g['low_r_median_speedup']:.3f}x` "
            f"(geomean `{g['low_r_geomean_speedup']:.3f}x`, `n >= 64` min speedup `{g['low_r_min_n64_speedup']:.3f}x`); "
            f"`r / n >= 0.75` median time ratio `candidate / base = {g['high_r_median_ratio']:.3f}` "
            f"(`r / n = 1.0` median ratio `{g['full_r_median_ratio']:.3f}`, `n >= 64` max ratio `{g['high_r_max_n64_ratio']:.3f}`)."
        )
    lines.extend(["", f"- **Overall gate status**: `{gates['overall']}`", ""])

    for dtype in DTYPES:
        for orient in ORIENTS:
            title_dtype = "f64" if dtype == "f64" else "Complex64"
            shape_desc = "(ratio * n) x n" if orient == "tall" else "n x (ratio * n)"
            lines.extend(
                [
                    f"## Same-library scaling table: `{title_dtype}`, `{orient}` (`{shape_desc}`, 1 thread)",
                    "",
                    "Median microseconds across alternating passes (`[min–max]` in brackets) and `speedup = base / candidate`.",
                    "",
                    "| `n` | aspect | shape | `r` (`r/n`) | `thin-svd-slice` (us) | `householder-truncated-svd` (us) | speedup (`base / cand`) |",
                    "|---:|---:|---|---:|---:|---:|---:|",
                ]
            )
            subset = [
                row
                for row in summary_rows
                if row["dtype"] == dtype and row["orient"] == orient
            ]
            for row in subset:
                frac = row["r"] / row["n"]
                lines.append(
                    f"| {row['n']} | {row['ratio']} | `{row['rows']}x{row['cols']}` | "
                    f"{row['r']} (`{frac:.2f}`) | "
                    f"{row['base_median_us']:.2f} [{row['base_min_us']:.2f}–{row['base_max_us']:.2f}] | "
                    f"{row['cand_median_us']:.2f} [{row['cand_min_us']:.2f}–{row['cand_max_us']:.2f}] | "
                    f"{row['speedup']:.3f}x |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="Baseline git revision (thin SVD + slice)")
    parser.add_argument("--head", default="HEAD", help="Candidate git revision (Householder truncated SVD)")
    parser.add_argument("--route", choices=("session", "eager"), default="session")
    parser.add_argument("--passes", type=int, default=5, help="Alternating paired passes per cell")
    parser.add_argument("--reps", type=int, default=7, help="Timed rounds per cell process")
    parser.add_argument("--cpu", default="", help="CPU core(s) to pin measured processes with taskset -c")
    parser.add_argument("--jobs", type=int, default=2, help="Cargo build --jobs")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--prepare-only", action="store_true", help="Extract base and candidate trees into --work-dir without building or running")
    parser.add_argument("--build-only", action="store_true", help="Extract and build both binaries into --work-dir without running")
    parser.add_argument("--base-bin", type=Path, help="Use a pre-built baseline binary")
    parser.add_argument("--head-bin", type=Path, help="Use a pre-built candidate binary")
    parser.add_argument("--keep-work", action="store_true", help="Keep --work-dir after completion")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    revs = {
        "base": run_text(["git", "-C", str(ROOT), "rev-parse", args.base]).strip(),
        "candidate": run_text(["git", "-C", str(ROOT), "rev-parse", args.head]).strip(),
    }
    harness_src = (HERE / "truncated_svd.rs").read_text(encoding="utf-8")

    if args.prepare_only:
        prepare_tree(revs["base"], work_dir / "src-base", harness_src)
        prepare_tree(revs["candidate"], work_dir / "src-candidate", harness_src)
        print(f"Prepared trees in {work_dir}/src-base and {work_dir}/src-candidate")
        return

    base_bin = args.base_bin.resolve() if args.base_bin else work_dir / "bin" / "issue1830-base"
    cand_bin = args.head_bin.resolve() if args.head_bin else work_dir / "bin" / "issue1830-candidate"

    if not (args.base_bin and args.head_bin):
        prepare_tree(revs["base"], work_dir / "src-base", harness_src)
        prepare_tree(revs["candidate"], work_dir / "src-candidate", harness_src)
        build_arm(work_dir / "src-base", work_dir / "tgt-base", base_bin, args.jobs)
        build_arm(work_dir / "src-candidate", work_dir / "tgt-candidate", cand_bin, args.jobs)
        shutil.rmtree(work_dir / "src-base", ignore_errors=True)
        shutil.rmtree(work_dir / "src-candidate", ignore_errors=True)
        shutil.rmtree(work_dir / "tgt-base", ignore_errors=True)
        shutil.rmtree(work_dir / "tgt-candidate", ignore_errors=True)

    if args.build_only:
        print(f"Built {base_bin} and {cand_bin}")
        return

    bin_hashes = {
        "base": sha256_file(base_bin),
        "candidate": sha256_file(cand_bin),
    }
    (HERE / "revisions.txt").write_text(
        f"base {revs['base']}\ncandidate {revs['candidate']}\n",
        encoding="utf-8",
    )
    (HERE / "binaries-sha256.txt").write_text(
        f"{bin_hashes['base']}  thin-svd-slice\n{bin_hashes['candidate']}  householder-truncated-svd\n",
        encoding="utf-8",
    )
    (HERE / "rustc.txt").write_text(run_text(["rustc", "-Vv"]), encoding="utf-8")
    (HERE / "host.txt").write_text(host_description(), encoding="utf-8")

    pinned_cpus = parse_cpu_list(args.cpu) if args.cpu else []
    busy_before = sample_foreign_busy(pinned_cpus, 0.5)
    load_before = loadavg_tuple()

    env = dict(os.environ, **SINGLE_THREAD_ENV)

    def invoke(binary: Path, subargs: list[str]) -> str:
        cmd = [str(binary), *subargs]
        if args.cpu:
            cmd = ["taskset", "-c", args.cpu, *cmd]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"command {cmd} failed (exit {proc.returncode}):\n{proc.stderr}"
            )
        return proc.stdout.strip()

    # Initial 1.0 s wall-clock prime on the target core.
    invoke(base_bin, ["prime", "1000"])

    cells = [
        (dtype, orient, n, ratio, int(round(n * frac)))
        for dtype in DTYPES
        for orient in ORIENTS
        for n in NS
        for ratio in RATIOS
        for frac in R_FRACS
    ]

    bins = {"base": base_bin, "candidate": cand_bin}
    raw_rows: list[dict] = []
    per_cell: dict[tuple, dict[str, list[dict]]] = {cell: {"base": [], "candidate": []} for cell in cells}

    for pass_idx in range(args.passes):
        arm_order = ("base", "candidate") if pass_idx % 2 == 0 else ("candidate", "base")
        for cell in cells:
            dtype, orient, n, ratio, r = cell
            pair_obs: dict[str, dict] = {}
            for arm in arm_order:
                out_line = invoke(
                    bins[arm],
                    [
                        "cell",
                        args.route,
                        dtype,
                        orient,
                        str(n),
                        str(ratio),
                        str(r),
                        str(args.reps),
                        "20",
                    ],
                )
                parsed = parse_cell_line(out_line)
                parsed["rank_r"] = r
                parsed["pass"] = pass_idx
                parsed["arm"] = arm
                per_cell[cell][arm].append(parsed)
                raw_rows.append(parsed)
                pair_obs[arm] = parsed
            check_parity(pair_obs["base"], pair_obs["candidate"])
        print(f"completed pass {pass_idx + 1}/{args.passes}", flush=True)

    load_after = loadavg_tuple()
    busy_after = sample_foreign_busy(pinned_cpus, 0.5)

    contaminated = any(v >= 0.05 for v in busy_before.values()) or any(
        v >= 0.05 for v in busy_after.values()
    )
    guard = {
        "verdict": "INCONCLUSIVE" if contaminated else "CLEAN",
        "cpu": args.cpu or None,
        "load_before": load_before,
        "load_after": load_after,
        "busy_before": {str(k): round(v, 4) for k, v in busy_before.items()},
        "busy_after": {str(k): round(v, 4) for k, v in busy_after.items()},
    }

    raw_fields = [
        "pass",
        "arm",
        "dtype",
        "orient",
        "n",
        "ratio",
        "rows",
        "cols",
        "r",
        "iters",
        "median_us",
        "sigma_0",
        "sv_weighted",
        "input_norm",
        "sum_re",
        "sum_im",
        "sum_sq",
        "max_abs",
        "pos_weighted_re",
        "pos_weighted_im",
        "rel_frob_err",
    ]
    with (HERE / "raw_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows: list[dict] = []
    max_rel_err_diff = 0.0
    max_full_rank_err = 0.0
    for cell in cells:
        dtype, orient, n, ratio, r = cell
        b_samples = [float(x["median_us"]) for x in per_cell[cell]["base"]]
        c_samples = [float(x["median_us"]) for x in per_cell[cell]["candidate"]]
        b_med = median(b_samples)
        c_med = median(c_samples)
        b_obs = per_cell[cell]["base"][0]
        c_obs = per_cell[cell]["candidate"][0]
        err_diff = abs(float(c_obs["rel_frob_err"]) - float(b_obs["rel_frob_err"]))
        max_rel_err_diff = max(max_rel_err_diff, err_diff)
        if r == n:
            max_full_rank_err = max(max_full_rank_err, float(c_obs["rel_frob_err"]))
        summary_rows.append(
            {
                "dtype": dtype,
                "orient": orient,
                "n": n,
                "ratio": ratio,
                "rows": int(b_obs["rows"]),
                "cols": int(b_obs["cols"]),
                "r": r,
                "r_over_n": r / n,
                "base_median_us": round(b_med, 4),
                "base_min_us": round(min(b_samples), 4),
                "base_max_us": round(max(b_samples), 4),
                "cand_median_us": round(c_med, 4),
                "cand_min_us": round(min(c_samples), 4),
                "cand_max_us": round(max(c_samples), 4),
                "speedup": round(b_med / c_med, 6),
                "cand_over_base": round(c_med / b_med, 6),
                "rel_frob_err_base": float(b_obs["rel_frob_err"]),
                "rel_frob_err_cand": float(c_obs["rel_frob_err"]),
            }
        )

    with (HERE / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    by_dtype: dict[str, dict] = {}
    all_pass = not contaminated
    for dtype in DTYPES:
        sub = [row for row in summary_rows if row["dtype"] == dtype]
        low = [row for row in sub if row["r_over_n"] <= 0.5]
        low_n64 = [row for row in low if row["n"] >= 64]
        high = [row for row in sub if row["r_over_n"] >= 0.75]
        high_n64 = [row for row in high if row["n"] >= 64]
        full = [row for row in sub if row["r"] == row["n"]]

        low_med_sp = median(row["speedup"] for row in low)
        low_geo_sp = geomean([row["speedup"] for row in low])
        low_min_n64_sp = min(row["speedup"] for row in low_n64)
        high_med_rat = median(row["cand_over_base"] for row in high)
        full_med_rat = median(row["cand_over_base"] for row in full)
        high_max_n64_rat = max(row["cand_over_base"] for row in high_n64)

        dtype_pass = (
            low_med_sp > 1.05
            and low_geo_sp > 1.05
            and low_min_n64_sp > 1.0
            and high_med_rat <= 1.05
            and full_med_rat <= 1.05
            and high_max_n64_rat <= 1.10
        )
        all_pass = all_pass and dtype_pass
        by_dtype[dtype] = {
            "low_r_median_speedup": round(low_med_sp, 4),
            "low_r_geomean_speedup": round(low_geo_sp, 4),
            "low_r_min_n64_speedup": round(low_min_n64_sp, 4),
            "high_r_median_ratio": round(high_med_rat, 4),
            "full_r_median_ratio": round(full_med_rat, 4),
            "high_r_max_n64_ratio": round(high_max_n64_rat, 4),
            "pass": dtype_pass,
        }

    gates = {
        "overall": "INCONCLUSIVE" if contaminated else ("PASS" if all_pass else "FAIL"),
        "max_rel_err_diff": max_rel_err_diff,
        "max_full_rank_err": max_full_rank_err,
        "by_dtype": by_dtype,
        "guard": guard,
    }
    (HERE / "report.json").write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")
    (HERE / "README.md").write_text(
        render_readme(summary_rows, revs, bin_hashes, guard, gates, args),
        encoding="utf-8",
    )

    if not args.keep_work and not (args.base_bin or args.head_bin):
        shutil.rmtree(work_dir, ignore_errors=True)

    print(json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
