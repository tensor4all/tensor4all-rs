# Scale-safe argmax scan timing evidence (#1986)

## Pre-review final measurement

- Baseline: `6c7a65f31ef7bc04a4dad3b891e04613039690d7` (`main`, with #1982 merged).
- Candidate: `0f730a2452fbbf554787edade66a83b37d19a264`.
- One single-threaded, isolated run on an AMD Ryzen 9 6900HX under WSL2. Values were finite, ordinary scale and monotone. Cases were contiguous 128×256 matrix argmax and 256-value first-pivot search for f32, f64, c32, and c64.
- Each case checked equal selected outputs before timing. Each of three implementations was primed for 500 ms. Twelve 250 ms paired samples were collected for baseline A vs an independent baseline B control and baseline A vs candidate, alternating execution order. The table reports medians and ratios.
- The protocol was revised after the first five complete runs: baseline medians differed by up to about 15% between runs with six samples per lane. The final protocol adds the duplicate-baseline control and 12 pairs. Its pre-registered acceptance limits are 3% control deviation and at most 3% candidate slowdown.
- The complete isolated run reported `verdict=CLEAN`; the per-case control and performance gates below are reported separately.

## Pre-review results

`candidate ratio` is candidate median divided by baseline A median. A control ratio outside 0.97–1.03 is marked noisy and does not support a reliable candidate comparison for that case.

| Case | Control A (ns) | Control B (ns) | B/A | Baseline A (ns) | Candidate (ns) | Candidate/A | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `submatrix_argmax` f64 | 12,116.24 | 12,766.35 | 1.05366 | 12,014.92 | 12,905.68 | 1.07414 | control noisy; candidate measured +7.41% |
| `submatrix_argmax` f32 | 15,652.03 | 16,309.37 | 1.04200 | 15,730.40 | 15,433.50 | 0.98113 | control noisy; candidate measured −1.89% |
| `submatrix_argmax` c64 | 22,414.99 | 22,627.15 | 1.00947 | 22,334.74 | 17,336.58 | 0.77622 | control stable; candidate measured −22.38% |
| `submatrix_argmax` c32 | 20,065.64 | 22,271.60 | 1.10994 | 20,095.77 | 18,334.35 | 0.91235 | control noisy; candidate measured −8.77% |
| `opt_first_pivot` f64 | 984.74 | 986.18 | 1.00146 | 987.86 | 1,009.44 | 1.02184 | control stable; candidate measured +2.18% |
| `opt_first_pivot` f32 | 1,002.94 | 1,007.02 | 1.00407 | 1,004.96 | 1,011.83 | 1.00683 | control stable; candidate measured +0.68% |
| `opt_first_pivot` c64 | 1,008.25 | 1,010.04 | 1.00178 | 1,005.29 | 1,019.30 | 1.01394 | control stable; candidate measured +1.39% |
| `opt_first_pivot` c32 | 1,009.57 | 1,008.96 | 0.99940 | 1,007.45 | 1,060.68 | 1.05284 | control stable; candidate measured +5.28% (over limit) |

## Pre-review interpretation

- The backend f64, f32, and c32 baseline controls differ by more than 3%, so those cases are inconclusive under the registered noise rule. c64 is faster in the candidate run with a stable control.
- The f64, f32, and c64 first-pivot cases are within the 3% allowance. The c32 first-pivot control is stable and its candidate median is 5.28% slower, beyond the registered limit.
- The c32 first-pivot slowdown in this pre-review candidate was +5.28%; it was reported for review and then changed in response to review feedback. This evidence does not establish end-to-end TensorCI throughput.

## Review-fix measurement

- Baseline: `6c7a65f31ef7bc04a4dad3b891e04613039690d7` (`main`, with #1982 merged).
- Candidate: `9af67e5a481c7ec0f32175b2f5a21e2df3003738`.
- This was one complete run under the same protocol as the pre-review measurement: baseline A/B control, 12 paired samples per lane, 500 ms priming, 250 ms per sample, alternating order, same eight cases, and the same 3% control and slowdown thresholds. Protocol conditions were set after the first five runs; the review fix did not change them.
- All eight selected outputs matched between both baseline implementations and the candidate. The complete isolated run returned `verdict=CLEAN` and took 108.07 seconds. Control and candidate gates are reported individually below.
- Six pre-review implementation variants had been measured; this review fix is the seventh measured candidate. No individual case was selected for another run.

| Case | Control A (ns) | Control B (ns) | B/A | Baseline A (ns) | Candidate (ns) | Candidate/A | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `submatrix_argmax` f64 | 11,725.79 | 10,986.02 | 0.93691 | 10,994.27 | 11,024.04 | 1.00271 | noisy control; candidate measured +0.27% |
| `submatrix_argmax` f32 | 15,415.90 | 14,640.79 | 0.94972 | 14,409.24 | 14,811.16 | 1.02789 | noisy control; candidate measured +2.79% |
| `submatrix_argmax` c64 | 22,482.16 | 22,225.02 | 0.98856 | 22,520.75 | 15,404.72 | 0.68402 | stable control; candidate measured −31.60% |
| `submatrix_argmax` c32 | 22,232.67 | 19,934.51 | 0.89663 | 22,197.72 | 18,132.14 | 0.81685 | noisy control; candidate measured −18.32% |
| `opt_first_pivot` f64 | 976.79 | 977.17 | 1.00039 | 979.11 | 1,005.88 | 1.02734 | stable control; candidate measured +2.73% |
| `opt_first_pivot` f32 | 999.66 | 1,001.28 | 1.00162 | 999.29 | 1,003.96 | 1.00468 | stable control; candidate measured +0.47% |
| `opt_first_pivot` c64 | 1,001.08 | 1,003.60 | 1.00252 | 998.80 | 1,008.37 | 1.00958 | stable control; candidate measured +0.96% |
| `opt_first_pivot` c32 | 1,005.30 | 1,003.85 | 0.99856 | 1,008.40 | 1,010.15 | 1.00173 | stable control; candidate measured +0.17% |

The three `submatrix_argmax` controls for f64, f32, and c32 fall outside 0.97–1.03, so those candidate comparisons remain inconclusive. The c64 control is stable and the candidate is 31.60% faster. All four `opt_first_pivot` controls are stable and each candidate is within the 3% allowance; the c32 result is +0.17%, down from +5.28% in the pre-review measurement. After the run, a lint-only refactor collected the cold helper's state in a private struct and collapsed an equivalent nested condition. The ordinary-scale hot loop and comparison decisions were unchanged; no timing rerun was made.
