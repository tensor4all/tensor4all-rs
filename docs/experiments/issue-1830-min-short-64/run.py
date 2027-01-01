#!/usr/bin/env python3
"""Paired release-mode microbenchmark for issue #1830 with `min(m, n) >= 64` (PR #1861).

Compares `thin-svd-slice` (--base, default `git merge-base HEAD origin/main`)
against `householder-truncated-svd-min64` (--head, default `HEAD`) across the
144 rectangular cells (`ratio in {2, 4, 8}`, `tall` and `wide`) plus the 24
square thin-SVD cells (`ratio = 1`) using the shared public-API harness
(`../issue-1830/truncated_svd.rs`), verifies 1-thread execution and cross-arm
numerical parity on every cell, runs 5 alternating paired passes of 7 timed
rounds, evaluates the predeclared gates of `protocol.md`, and writes
`README.md`, `report.json`, and CSV artifacts here.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE_EXP = HERE.parent / "issue-1830"
ROOT = HERE.parents[2]
DEFAULT_WORK = ROOT / "target" / "issue-1830-min-short-64"


def _load_shared():
    spec = importlib.util.spec_from_file_location("issue1830_run", BASE_EXP / "run.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load shared runner from {BASE_EXP / 'run.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHARED = _load_shared()
DTYPES = SHARED.DTYPES
NS = SHARED.NS
RECT_ORIENTS = SHARED.ORIENTS
RECT_RATIOS = SHARED.RATIOS
R_FRACS = SHARED.R_FRACS


def resolve_revisions(base_arg: str | None, head_arg: str) -> dict[str, str]:
    cand = SHARED.run_text(["git", "-C", str(ROOT), "rev-parse", head_arg]).strip()
    if base_arg:
        base = SHARED.run_text(["git", "-C", str(ROOT), "rev-parse", base_arg]).strip()
    else:
        base = SHARED.run_text(
            ["git", "-C", str(ROOT), "merge-base", cand, "origin/main"]
        ).strip()
    return {"base": base, "candidate": cand}


def render_readme(
    summary_rows: list[dict],
    revs: dict[str, str],
    bin_hashes: dict[str, str],
    guard: dict,
    gates: dict,
    args: argparse.Namespace,
) -> str:
    lines: list[str] = [
        "# Rectangular truncated SVD with `min(m, n) >= 64` guard (#1830)",
        "",
        "Release-mode 1-thread paired comparison within `tensor4all-core` between",
        "`thin-svd-slice` (merge base with `main`) and",
        "`householder-truncated-svd-min64` (`householder_qr` -> `svd(R)` ->",
        "`apply_q_left` on the `r` kept singular vectors for `min(m, n) >= 64` and",
        "`max(m, n) / min(m, n) > 11 / 6`, falling back to `thin-svd-slice` with",
        "borrowed pool-retaining slice copies otherwise), following the predeclared",
        "[protocol](protocol.md). Earlier unguarded measurements remain in",
        "[`../issue-1830/`](../issue-1830/).",
        "",
        "At `n = 32` (`min(rows, cols) = 32 < 64`) and on square matrices (`ratio = 1`),",
        "both arms execute the identical thin-SVD route, so those 72 cells (`48` at",
        "`n = 32` plus `24` square) also show the run's measurement noise on the pinned",
        "core. An initial run at `b03604fe` before restoring borrowed slice copies on the",
        "thin session route failed gate 3 on `n = 32` `f64` (`32x256` `r = 32`: `1.1354`;",
        "`256x32` `r = 32`: `1.0391`; plus `256x32` `r = 16`: `1.0260`) and is preserved",
        "beside this data in [`run1-b03604fe-failed-report.json`](run1-b03604fe-failed-report.json)",
        "and [`run1-b03604fe-failed-summary.csv`](run1-b03604fe-failed-summary.csv).",
        "",
        "## Revisions and environment",
        "",
        f"- **`thin-svd-slice` (base)**: `{revs['base']}` (`binary sha256: {bin_hashes['base']}`)",
        f"- **`householder-truncated-svd-min64` (candidate)**: `{revs['candidate']}` (`binary sha256: {bin_hashes['candidate']}`)",
        f"- **Route**: `{args.route}` (`factorize_on_session` with 1-thread `CpuBackend`)",
        f"- **Schedule**: `{args.passes}` alternating passes per cell across `168` cells (`144` rectangular + `24` square), `{args.reps}` timed rounds per process after 1 warm-up round and 20 ms prime (plus 1.0 s initial suite prime)",
        f"- **CPU pinning**: `{args.cpu or 'unpinned'}`",
        f"- **Load average (before -> after)**: `{guard['load_before']}` -> `{guard['load_after']}`",
        "- **Host**: see [`host.txt`](host.txt) and [`rustc.txt`](rustc.txt); raw observations in [`raw_samples.csv`](raw_samples.csv) and [`summary.csv`](summary.csv)",
        "",
        "## Parity and gate summary",
        "",
        f"- **Host validity (gate 4)**: `{guard['verdict']}`"
        + (
            f" (pinned-core idle check `before={guard['busy_before']}`, `after={guard['busy_after']}`, limit `< 0.05`)"
            if guard["busy_before"]
            else ""
        ),
        "- **Numerical parity (gate 1)**: all 168 cells (`144` rectangular + `24` square) checked",
        "  outside the timer on retained `rank`, index-weighted singular values, reconstructed",
        "  matrix `sum`, `sum_sq` (`||A_r||_F^2`), `max_abs`, transpose-sensitive",
        "  position-weighted sum, and `||A_r - A||_F / ||A||_F` (`<= 1e-12` at `r / n = 1.0`).",
        f"  Max cross-arm relative Frobenius difference: `{gates['max_rel_err_diff']:.3e}`;",
        f"  max `r / n = 1.0` reconstruction residual: `{gates['max_full_rank_err']:.3e}`.",
    ]
    for dtype in DTYPES:
        g = gates["by_dtype"][dtype]
        sq = gates["square_by_dtype"][dtype]
        label = "f64" if dtype == "f64" else "Complex64"
        lines.append(
            f"- **`{label}` gates (gates 2, 3 & 5)**: "
            f"rectangular `r / n <= 0.5`, `n in {{64, 128}}` geomean speedup `{g['low_r_n64_geomean_speedup']:.3f}x` (`> 1.05`), "
            f"min cell speedup `{g['low_r_n64_min_speedup']:.3f}x` (`> 1.00`); "
            f"rectangular `r / n >= 0.75`, `n in {{32, 64, 128}}` max `candidate / base = {g['high_r_all_max_ratio']:.3f}` (`<= 1.02`), "
            f"`r / n = 1.0` median `candidate / base = {g['full_r_all_median_ratio']:.3f}` (`<= 1.01`); "
            f"square `ratio = 1` median `candidate / base = {sq['median_ratio']:.3f}` (`<= 1.01`), "
            f"max `candidate / base = {sq['max_ratio']:.3f}` (`<= 1.05`)."
        )
    lines.extend(
        [
            "",
            f"- **Overall gate status**: `{gates['overall']}`",
            "",
            "## Rectangular summary by short dimension `n` (`ratio in {2, 4, 8}`, `144` cells)",
            "",
            "| `n` | active candidate route | scalar | `r/n <= 0.5` geomean speedup | `r/n <= 0.5` min speedup | `r/n = 1.0` median `cand/base` | `r/n >= 0.75` max `cand/base` | all-`r` max `cand/base` |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for n in NS:
        route_desc = "thin SVD (both arms)" if n < 64 else "Householder truncated SVD"
        for dtype in DTYPES:
            label = "f64" if dtype == "f64" else "Complex64"
            bn = gates["by_n"][str(n)][dtype]
            lines.append(
                f"| {n} | {route_desc} | `{label}` | "
                f"`{bn['low_r_geomean_speedup']:.3f}x` | "
                f"`{bn['low_r_min_speedup']:.3f}x` | "
                f"`{bn['full_r_median_ratio']:.3f}` | "
                f"`{bn['high_r_max_ratio']:.3f}` | "
                f"`{bn['all_r_max_ratio']:.3f}` |"
            )
    lines.extend(
        [
            "",
            "## Square thin-SVD summary by `n` (`ratio = 1`, `24` cells, thin SVD in both arms)",
            "",
            "| `n` | scalar | median `cand/base` | min `cand/base` | max `cand/base` |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for n in NS:
        for dtype in DTYPES:
            label = "f64" if dtype == "f64" else "Complex64"
            sn = gates["square_by_n"][str(n)][dtype]
            lines.append(
                f"| {n} | `{label}` | `{sn['median_ratio']:.3f}` | `{sn['min_ratio']:.3f}` | `{sn['max_ratio']:.3f}` |"
            )
    lines.append("")

    for dtype in DTYPES:
        for orient, shape_desc in (
            ("tall", "(ratio * n) x n"),
            ("wide", "n x (ratio * n)"),
            ("square", "n x n"),
        ):
            title_dtype = "f64" if dtype == "f64" else "Complex64"
            lines.extend(
                [
                    f"## Same-library scaling table: `{title_dtype}`, `{orient}` (`{shape_desc}`, 1 thread)",
                    "",
                    "Median microseconds across alternating passes (`[min–max]` in brackets) and `speedup = base / candidate`.",
                    "",
                    "| `n` | aspect | shape | `r` (`r/n`) | `thin-svd-slice` (us) | `candidate` (us) | speedup (`base / cand`) | `cand / base` |",
                    "|---:|---:|---|---:|---:|---:|---:|---:|",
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
                    f"{row['speedup']:.3f}x | "
                    f"{row['cand_over_base']:.3f} |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        default=None,
        help="Baseline git revision (default: git merge-base HEAD origin/main)",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Candidate git revision (default: HEAD)",
    )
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
    revs = resolve_revisions(args.base, args.head)
    harness_src = (BASE_EXP / "truncated_svd.rs").read_text(encoding="utf-8")

    if args.prepare_only:
        SHARED.prepare_tree(revs["base"], work_dir / "src-base", harness_src)
        SHARED.prepare_tree(revs["candidate"], work_dir / "src-candidate", harness_src)
        base_lock = SHARED.sha256_file(work_dir / "src-base" / "Cargo.lock")
        cand_lock = SHARED.sha256_file(work_dir / "src-candidate" / "Cargo.lock")
        if base_lock != cand_lock:
            raise RuntimeError(f"Cargo.lock differs between base ({base_lock}) and candidate ({cand_lock})")
        print(f"Prepared trees in {work_dir}/src-base and {work_dir}/src-candidate (Cargo.lock sha256={base_lock})")
        return

    base_bin = args.base_bin.resolve() if args.base_bin else work_dir / "bin" / "issue1830-min64-base"
    cand_bin = args.head_bin.resolve() if args.head_bin else work_dir / "bin" / "issue1830-min64-candidate"

    if not (args.base_bin and args.head_bin):
        SHARED.prepare_tree(revs["base"], work_dir / "src-base", harness_src)
        SHARED.prepare_tree(revs["candidate"], work_dir / "src-candidate", harness_src)
        base_lock = SHARED.sha256_file(work_dir / "src-base" / "Cargo.lock")
        cand_lock = SHARED.sha256_file(work_dir / "src-candidate" / "Cargo.lock")
        if base_lock != cand_lock:
            raise RuntimeError(f"Cargo.lock differs between base ({base_lock}) and candidate ({cand_lock})")
        SHARED.build_arm(work_dir / "src-base", work_dir / "tgt-base", base_bin, args.jobs)
        SHARED.build_arm(work_dir / "src-candidate", work_dir / "tgt-candidate", cand_bin, args.jobs)
        shutil.rmtree(work_dir / "src-base", ignore_errors=True)
        shutil.rmtree(work_dir / "src-candidate", ignore_errors=True)
        shutil.rmtree(work_dir / "tgt-base", ignore_errors=True)
        shutil.rmtree(work_dir / "tgt-candidate", ignore_errors=True)

    bin_hashes = {
        "base": SHARED.sha256_file(base_bin),
        "candidate": SHARED.sha256_file(cand_bin),
    }
    if bin_hashes["base"] == bin_hashes["candidate"]:
        raise RuntimeError(f"base and candidate binaries have identical sha256 ({bin_hashes['base']})")

    if args.build_only:
        print(f"Built {base_bin} ({bin_hashes['base']}) and {cand_bin} ({bin_hashes['candidate']})")
        return

    (HERE / "revisions.txt").write_text(
        f"base {revs['base']}\ncandidate {revs['candidate']}\n",
        encoding="utf-8",
    )
    (HERE / "binaries-sha256.txt").write_text(
        f"{bin_hashes['base']}  thin-svd-slice\n{bin_hashes['candidate']}  householder-truncated-svd-min64\n",
        encoding="utf-8",
    )
    (HERE / "rustc.txt").write_text(SHARED.run_text(["rustc", "-Vv"]), encoding="utf-8")
    (HERE / "host.txt").write_text(SHARED.host_description(), encoding="utf-8")

    pinned_cpus = SHARED.parse_cpu_list(args.cpu) if args.cpu else []
    busy_before = SHARED.sample_foreign_busy(pinned_cpus, 0.5)
    load_before = SHARED.loadavg_tuple()

    env = dict(os.environ, **SHARED.SINGLE_THREAD_ENV)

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

    invoke(base_bin, ["prime", "1000"])

    rect_cells = [
        (dtype, orient, n, ratio, int(round(n * frac)))
        for dtype in DTYPES
        for orient in RECT_ORIENTS
        for n in NS
        for ratio in RECT_RATIOS
        for frac in R_FRACS
    ]
    square_cells = [
        (dtype, "square", n, 1, int(round(n * frac)))
        for dtype in DTYPES
        for n in NS
        for frac in R_FRACS
    ]
    cells = rect_cells + square_cells

    bins = {"base": base_bin, "candidate": cand_bin}
    raw_rows: list[dict] = []
    per_cell: dict[tuple, dict[str, list[dict]]] = {
        cell: {"base": [], "candidate": []} for cell in cells
    }

    for pass_idx in range(args.passes):
        arm_order = ("base", "candidate") if pass_idx % 2 == 0 else ("candidate", "base")
        for cell in cells:
            dtype, orient, n, ratio, r = cell
            cli_orient = "tall" if orient == "square" else orient
            pair_obs: dict[str, dict] = {}
            for arm in arm_order:
                out_line = invoke(
                    bins[arm],
                    [
                        "cell",
                        args.route,
                        dtype,
                        cli_orient,
                        str(n),
                        str(ratio),
                        str(r),
                        str(args.reps),
                        "20",
                    ],
                )
                parsed = SHARED.parse_cell_line(out_line)
                parsed["orient"] = orient
                parsed["rank_r"] = r
                parsed["pass"] = pass_idx
                parsed["arm"] = arm
                per_cell[cell][arm].append(parsed)
                raw_rows.append(parsed)
                pair_obs[arm] = parsed
            SHARED.check_parity(pair_obs["base"], pair_obs["candidate"])
        print(f"completed pass {pass_idx + 1}/{args.passes}", flush=True)

    load_after = SHARED.loadavg_tuple()
    busy_after = SHARED.sample_foreign_busy(pinned_cpus, 0.5)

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
    exact_metrics: list[dict] = []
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
        exact_sp = b_med / c_med
        exact_rat = c_med / b_med
        exact_metrics.append(
            {
                "dtype": dtype,
                "orient": orient,
                "n": n,
                "ratio": ratio,
                "r": r,
                "r_over_n": r / n,
                "speedup": exact_sp,
                "cand_over_base": exact_rat,
            }
        )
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
                "speedup": round(exact_sp, 6),
                "cand_over_base": round(exact_rat, 6),
                "rel_frob_err_base": float(b_obs["rel_frob_err"]),
                "rel_frob_err_cand": float(c_obs["rel_frob_err"]),
            }
        )

    with (HERE / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    by_dtype: dict[str, dict] = {}
    square_by_dtype: dict[str, dict] = {}
    all_pass = (not contaminated) and (max_full_rank_err <= 1e-12)
    for dtype in DTYPES:
        rect_sub = [
            row
            for row in exact_metrics
            if row["dtype"] == dtype and row["orient"] != "square"
        ]
        low_n64 = [
            row
            for row in rect_sub
            if row["r_over_n"] <= 0.5 and row["n"] in (64, 128)
        ]
        high_all = [row for row in rect_sub if row["r_over_n"] >= 0.75]
        full_all = [row for row in rect_sub if row["r"] == row["n"]]

        low_n64_min_sp = min(row["speedup"] for row in low_n64)
        low_n64_geo_sp = SHARED.geomean([row["speedup"] for row in low_n64])
        high_all_max_rat = max(row["cand_over_base"] for row in high_all)
        full_all_med_rat = median(row["cand_over_base"] for row in full_all)

        rect_pass = (
            low_n64_min_sp > 1.0
            and low_n64_geo_sp > 1.05
            and high_all_max_rat <= 1.02
            and full_all_med_rat <= 1.01
        )
        by_dtype[dtype] = {
            "low_r_n64_min_speedup": round(low_n64_min_sp, 4),
            "low_r_n64_geomean_speedup": round(low_n64_geo_sp, 4),
            "high_r_all_max_ratio": round(high_all_max_rat, 4),
            "full_r_all_median_ratio": round(full_all_med_rat, 4),
            "pass": rect_pass,
        }

        sq_sub = [
            row
            for row in exact_metrics
            if row["dtype"] == dtype and row["orient"] == "square"
        ]
        sq_med_rat = median(row["cand_over_base"] for row in sq_sub)
        sq_min_rat = min(row["cand_over_base"] for row in sq_sub)
        sq_max_rat = max(row["cand_over_base"] for row in sq_sub)
        sq_pass = (sq_med_rat <= 1.01) and (sq_max_rat <= 1.05)
        square_by_dtype[dtype] = {
            "median_ratio": round(sq_med_rat, 4),
            "min_ratio": round(sq_min_rat, 4),
            "max_ratio": round(sq_max_rat, 4),
            "pass": sq_pass,
        }

        all_pass = all_pass and rect_pass and sq_pass

    by_n: dict[str, dict] = {}
    square_by_n: dict[str, dict] = {}
    for n in NS:
        by_n[str(n)] = {}
        square_by_n[str(n)] = {}
        for dtype in DTYPES:
            sub_n = [
                row
                for row in exact_metrics
                if row["n"] == n and row["dtype"] == dtype and row["orient"] != "square"
            ]
            low_n = [row for row in sub_n if row["r_over_n"] <= 0.5]
            high_n = [row for row in sub_n if row["r_over_n"] >= 0.75]
            full_n = [row for row in sub_n if row["r"] == row["n"]]
            by_n[str(n)][dtype] = {
                "low_r_geomean_speedup": round(SHARED.geomean([row["speedup"] for row in low_n]), 4),
                "low_r_min_speedup": round(min(row["speedup"] for row in low_n), 4),
                "full_r_median_ratio": round(median(row["cand_over_base"] for row in full_n), 4),
                "high_r_max_ratio": round(max(row["cand_over_base"] for row in high_n), 4),
                "all_r_max_ratio": round(max(row["cand_over_base"] for row in sub_n), 4),
            }

            sq_n = [
                row
                for row in exact_metrics
                if row["n"] == n and row["dtype"] == dtype and row["orient"] == "square"
            ]
            square_by_n[str(n)][dtype] = {
                "median_ratio": round(median(row["cand_over_base"] for row in sq_n), 4),
                "min_ratio": round(min(row["cand_over_base"] for row in sq_n), 4),
                "max_ratio": round(max(row["cand_over_base"] for row in sq_n), 4),
            }

    gates = {
        "overall": "INCONCLUSIVE" if contaminated else ("PASS" if all_pass else "FAIL"),
        "max_rel_err_diff": max_rel_err_diff,
        "max_full_rank_err": max_full_rank_err,
        "by_dtype": by_dtype,
        "square_by_dtype": square_by_dtype,
        "by_n": by_n,
        "square_by_n": square_by_n,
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
