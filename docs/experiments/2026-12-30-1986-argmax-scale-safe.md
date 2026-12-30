# Scale-safe argmax scan timing evidence (#1986)

## Compared revisions and protocol

- Baseline: `6c7a65f31ef7bc04a4dad3b891e04613039690d7` (`main`, with #1982 merged).
- Candidate: `0f730a2452fbbf554787edade66a83b37d19a264`.
- One single-threaded, isolated run on an AMD Ryzen 9 6900HX under WSL2. Values were finite, ordinary scale and monotone. Cases were contiguous 128×256 matrix argmax and 256-value first-pivot search for f32, f64, c32, and c64.
- Each case checked equal selected outputs before timing. Each of three implementations was primed for 500 ms. Twelve 250 ms paired samples were collected for baseline A vs an independent baseline B control and baseline A vs candidate, alternating execution order. The table reports medians and ratios.
- The protocol was revised after the first five complete runs: baseline medians differed by up to about 15% between runs with six samples per lane. The final protocol adds the duplicate-baseline control and 12 pairs. Its pre-registered acceptance limits are 3% control deviation and at most 3% candidate slowdown.
- The complete isolated run reported `verdict=CLEAN`; the per-case control and performance gates below are reported separately.

## Results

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

## Interpretation

- The backend f64, f32, and c32 baseline controls differ by more than 3%, so those cases are inconclusive under the registered noise rule. c64 is faster in the candidate run with a stable control.
- The f64, f32, and c64 first-pivot cases are within the 3% allowance. The c32 first-pivot control is stable and its candidate median is 5.28% slower, beyond the registered limit.
- No code was changed after this final run. The c32 first-pivot slowdown remains visible for review; this evidence does not establish end-to-end TensorCI throughput.
