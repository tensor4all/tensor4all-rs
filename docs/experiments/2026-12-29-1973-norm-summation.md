# Accuracy and speed of the tensor norm (#1973)

## Protocol

Fixed before the comparison of baseline and candidate was run.

- **Baseline:** main at `248be6ae`. **Candidate:** the source commit named under
  Results.
- **Benchmark:** the driver at the end of this file, one release build per
  version, same compiler, dependencies and target directory. Each run prints the
  median of 15 samples per case, each sample at least about 1.5 ms (or one call).
- **Cases:** `norm` of dense tensors of the four dtypes with 1 to 4194304
  elements; the scaled path (entries near 1e-200 and 1e200); a transposed view
  and `isapprox`; `norm_on_session`; the Krylov workload of #1848. All with one
  thread and with four threads.
- **Repetition:** seven pairs of runs per thread count, in alternating order.
- **Statistic:** per case, the median of the seven paired ratios candidate time /
  baseline time.
- **Acceptance:**
  - norm of dense tensors and `norm_on_session`, up to 64 elements: ratio at
    most 1.05, or at most 3 ns slower;
  - the same, more than 64 elements: ratio at most 1.02;
  - Krylov workload: ratio at most 1.02;
  - scaled path, transposed view, `isapprox`: ratio at most 1.10.
- **Noise:** the runs are alone on the machine and pinned to the same cores. If
  another process uses these cores, or if for more than 5% of the cases the
  middle five of the seven ratios spread by more than 10%, the whole comparison
  is inconclusive and is repeated completely.

### Amendment before the fourth comparison

The second and the third comparison were inconclusive by the noise rule. A call
on a small tensor takes about 200 ns, of which the sum is a few, and the whole
call differs by about 10 ns between processes. Seven pairs do not resolve 5%.
From the fourth comparison on:

- **Repetition:** 25 pairs of runs per thread count, in alternating order.
- **Noise:** the comparison is inconclusive if another process uses the cores, or
  if for more than 5% of the cases the 95% bootstrap interval of the median ratio
  is wider than 0.10.

Cases, statistic and acceptance limits are unchanged.

## Results

AMD Ryzen 9 6900HX, Linux (WSL2), rustc 1.100.1, release profile, default target
features. One thread on one core, four threads on four cores; the BLAS, OpenMP
and MKL thread variables were 1. The clock frequency was not fixed or recorded.

| comparison | candidate | outcome |
|---|---|---|
| 1 | blocks for contiguous values, a compensated scaled sum for all others | rejected: 1.25 to 1.99 times the time for extreme values and transposed views of 1024 or more elements |
| 2 | extreme values scaled once and summed in blocks; other layouts summed unscaled first | inconclusive by the noise rule (15 of 146 cases); 5 cases with at most 7 elements above the limit |
| 3 | also a plain loop below 8 elements; `isapprox` compares norms without logarithms | inconclusive by the noise rule (29 cases); 3 cases with at most 7 elements above the limit |
| 4 | the same program as 3, 25 pairs | **accepted**: all 146 cases within the limits, 4 with a wide interval |

Comparison 4, source commit `ffd4e66b` of the pull request. Times are medians in ns per call,
the ratio is the median of the paired ratios, with its 95% interval.

| threads | case | elements | baseline | candidate | ratio | interval |
|---:|---|---:|---:|---:|---:|---|
| 1 | huge-c64 | 4 | 211.6 | 205.8 | 0.976 | 0.958 to 0.991 |
| 1 | huge-c64 | 1024 | 2883.1 | 1251.9 | 0.436 | 0.430 to 0.438 |
| 1 | huge-c64 | 65536 | 172754.1 | 67935.8 | 0.395 | 0.389 to 0.398 |
| 1 | isapprox-f64 | 4 | 2785.1 | 2766.7 | 1.007 | 0.976 to 1.018 |
| 1 | isapprox-f64 | 1024 | 533200.0 | 528982.5 | 1.000 | 0.990 to 1.028 |
| 1 | isapprox-f64 | 65536 | 34176928.0 | 33851088.0 | 1.003 | 0.976 to 1.027 |
| 1 | krylov-expm-c64 | 256 | 123322.0 | 122531.0 | 0.986 | 0.982 to 1.006 |
| 1 | krylov-expm-c64 | 4096 | 4215952.0 | 4109399.0 | 0.976 | 0.961 to 1.002 |
| 1 | norm-c32 | 1 | 193.2 | 195.8 | 1.025 | 0.991 to 1.040 |
| 1 | norm-c32 | 2 | 196.3 | 198.9 | 1.012 | 0.991 to 1.020 |
| 1 | norm-c32 | 4 | 198.6 | 200.6 | 1.010 | 0.977 to 1.022 |
| 1 | norm-c32 | 7 | 199.3 | 200.8 | 1.007 | 0.973 to 1.028 |
| 1 | norm-c32 | 16 | 203.5 | 204.7 | 1.017 | 0.972 to 1.028 |
| 1 | norm-c32 | 32 | 214.6 | 204.5 | 0.967 | 0.938 to 0.988 |
| 1 | norm-c32 | 64 | 233.5 | 215.1 | 0.930 | 0.902 to 0.941 |
| 1 | norm-c32 | 65 | 234.8 | 217.0 | 0.927 | 0.904 to 0.940 |
| 1 | norm-c32 | 256 | 358.5 | 272.7 | 0.769 | 0.750 to 0.775 |
| 1 | norm-c32 | 1024 | 849.6 | 495.0 | 0.582 | 0.580 to 0.587 |
| 1 | norm-c32 | 4096 | 2826.7 | 1402.5 | 0.496 | 0.491 to 0.500 |
| 1 | norm-c32 | 65536 | 42500.7 | 19482.4 | 0.458 | 0.457 to 0.462 |
| 1 | norm-c32 | 1048576 | 697778.5 | 317796.5 | 0.454 | 0.451 to 0.465 |
| 1 | norm-c32 | 4194304 | 2915543.0 | 1981299.0 | 0.682 | 0.658 to 0.692 |
| 1 | norm-c64 | 1 | 193.2 | 192.2 | 0.994 | 0.962 to 1.007 |
| 1 | norm-c64 | 2 | 198.5 | 194.3 | 0.990 | 0.957 to 1.005 |
| 1 | norm-c64 | 4 | 200.2 | 197.7 | 0.979 | 0.958 to 0.999 |
| 1 | norm-c64 | 7 | 200.5 | 198.3 | 0.983 | 0.966 to 1.011 |
| 1 | norm-c64 | 16 | 204.7 | 198.9 | 0.971 | 0.945 to 1.001 |
| 1 | norm-c64 | 32 | 213.1 | 201.3 | 0.939 | 0.920 to 0.965 |
| 1 | norm-c64 | 64 | 233.6 | 213.4 | 0.911 | 0.894 to 0.928 |
| 1 | norm-c64 | 65 | 233.1 | 213.4 | 0.913 | 0.901 to 0.937 |
| 1 | norm-c64 | 256 | 357.4 | 263.3 | 0.738 | 0.724 to 0.747 |
| 1 | norm-c64 | 1024 | 854.0 | 468.0 | 0.550 | 0.537 to 0.555 |
| 1 | norm-c64 | 4096 | 2832.9 | 1297.8 | 0.459 | 0.456 to 0.462 |
| 1 | norm-c64 | 65536 | 42850.0 | 18077.0 | 0.422 | 0.420 to 0.424 |
| 1 | norm-c64 | 1048576 | 906640.0 | 750764.0 | 0.823 | 0.794 to 0.837 |
| 1 | norm-c64 | 4194304 | 4018351.0 | 3642227.0 | 0.917 | 0.909 to 0.921 |
| 1 | norm-f32 | 1 | 190.5 | 197.6 | 1.021 | 1.004 to 1.059 |
| 1 | norm-f32 | 2 | 195.5 | 200.6 | 1.020 | 0.999 to 1.045 |
| 1 | norm-f32 | 4 | 198.4 | 203.8 | 1.026 | 1.001 to 1.043 |
| 1 | norm-f32 | 7 | 198.2 | 204.8 | 1.037 | 0.999 to 1.041 |
| 1 | norm-f32 | 16 | 200.8 | 204.8 | 1.023 | 0.994 to 1.044 |
| 1 | norm-f32 | 32 | 210.4 | 204.1 | 0.972 | 0.956 to 0.988 |
| 1 | norm-f32 | 64 | 230.8 | 203.7 | 0.891 | 0.874 to 0.901 |
| 1 | norm-f32 | 65 | 231.5 | 213.7 | 0.921 | 0.908 to 0.942 |
| 1 | norm-f32 | 256 | 354.1 | 238.2 | 0.672 | 0.660 to 0.681 |
| 1 | norm-f32 | 1024 | 845.5 | 357.8 | 0.424 | 0.421 to 0.427 |
| 1 | norm-f32 | 4096 | 2790.6 | 841.9 | 0.302 | 0.300 to 0.304 |
| 1 | norm-f32 | 65536 | 41953.0 | 10414.2 | 0.248 | 0.247 to 0.249 |
| 1 | norm-f32 | 1048576 | 668844.5 | 171964.6 | 0.257 | 0.253 to 0.259 |
| 1 | norm-f32 | 4194304 | 2680549.0 | 914830.0 | 0.340 | 0.337 to 0.346 |
| 1 | norm-f64 | 1 | 200.6 | 203.3 | 1.009 | 0.995 to 1.041 |
| 1 | norm-f64 | 2 | 200.1 | 202.3 | 1.016 | 0.989 to 1.033 |
| 1 | norm-f64 | 4 | 201.8 | 203.8 | 1.007 | 0.984 to 1.031 |
| 1 | norm-f64 | 7 | 203.0 | 204.6 | 1.011 | 0.973 to 1.019 |
| 1 | norm-f64 | 16 | 203.8 | 205.0 | 1.008 | 0.978 to 1.032 |
| 1 | norm-f64 | 32 | 209.4 | 205.9 | 0.982 | 0.969 to 0.995 |
| 1 | norm-f64 | 64 | 230.8 | 207.2 | 0.899 | 0.882 to 0.912 |
| 1 | norm-f64 | 65 | 230.5 | 213.1 | 0.924 | 0.908 to 0.938 |
| 1 | norm-f64 | 256 | 354.1 | 234.7 | 0.661 | 0.650 to 0.675 |
| 1 | norm-f64 | 1024 | 846.1 | 336.4 | 0.395 | 0.389 to 0.402 |
| 1 | norm-f64 | 4096 | 2815.9 | 764.1 | 0.271 | 0.269 to 0.273 |
| 1 | norm-f64 | 65536 | 42272.3 | 9253.0 | 0.218 | 0.218 to 0.220 |
| 1 | norm-f64 | 1048576 | 694282.5 | 150506.3 | 0.217 | 0.210 to 0.226 |
| 1 | norm-f64 | 4194304 | 2865295.0 | 1696910.0 | 0.593 | 0.570 to 0.605 |
| 1 | session-c64 | 4 | 564.2 | 556.8 | 0.994 | 0.978 to 1.002 |
| 1 | session-c64 | 1024 | 1223.8 | 835.2 | 0.685 | 0.681 to 0.686 |
| 1 | session-c64 | 65536 | 43421.6 | 18470.4 | 0.424 | 0.422 to 0.430 |
| 1 | tiny-f64 | 4 | 214.2 | 213.8 | 1.008 | 0.986 to 1.028 |
| 1 | tiny-f64 | 1024 | 2216.8 | 1007.2 | 0.453 | 0.448 to 0.460 |
| 1 | tiny-f64 | 65536 | 129355.6 | 49851.1 | 0.384 | 0.382 to 0.386 |
| 1 | transposed-f64 | 4 | 2283.5 | 2270.3 | 0.995 | 0.977 to 1.003 |
| 1 | transposed-f64 | 1024 | 10014.3 | 9752.6 | 0.974 | 0.969 to 1.060 |
| 1 | transposed-f64 | 65536 | 488672.0 | 466680.5 | 0.960 | 0.946 to 1.079 (wide) |
| 4 | huge-c64 | 4 | 210.0 | 206.3 | 0.976 | 0.955 to 0.993 |
| 4 | huge-c64 | 1024 | 2875.6 | 1249.8 | 0.435 | 0.431 to 0.438 |
| 4 | huge-c64 | 65536 | 173027.7 | 68051.8 | 0.395 | 0.393 to 0.398 |
| 4 | isapprox-f64 | 4 | 2812.8 | 2818.8 | 0.993 | 0.982 to 1.009 |
| 4 | isapprox-f64 | 1024 | 536145.5 | 536491.0 | 1.017 | 0.990 to 1.037 |
| 4 | isapprox-f64 | 65536 | 34093282.0 | 34131900.0 | 1.003 | 0.988 to 1.027 |
| 4 | krylov-expm-c64 | 256 | 124144.0 | 123762.0 | 1.003 | 0.984 to 1.011 |
| 4 | krylov-expm-c64 | 4096 | 8387062.0 | 8422828.0 | 0.992 | 0.979 to 1.007 |
| 4 | norm-c32 | 1 | 193.3 | 198.0 | 1.026 | 1.007 to 1.036 |
| 4 | norm-c32 | 2 | 198.0 | 201.4 | 1.017 | 1.002 to 1.034 |
| 4 | norm-c32 | 4 | 199.5 | 202.4 | 1.017 | 1.012 to 1.023 |
| 4 | norm-c32 | 7 | 201.4 | 203.3 | 1.019 | 1.004 to 1.031 |
| 4 | norm-c32 | 16 | 203.7 | 206.0 | 1.014 | 1.005 to 1.026 |
| 4 | norm-c32 | 32 | 214.2 | 207.7 | 0.970 | 0.958 to 0.980 |
| 4 | norm-c32 | 64 | 234.4 | 218.2 | 0.924 | 0.918 to 0.944 |
| 4 | norm-c32 | 65 | 235.6 | 218.1 | 0.924 | 0.923 to 0.929 |
| 4 | norm-c32 | 256 | 356.6 | 274.0 | 0.765 | 0.760 to 0.776 |
| 4 | norm-c32 | 1024 | 850.4 | 496.2 | 0.582 | 0.577 to 0.587 |
| 4 | norm-c32 | 4096 | 2829.3 | 1403.0 | 0.496 | 0.489 to 0.498 |
| 4 | norm-c32 | 65536 | 42499.4 | 19489.8 | 0.459 | 0.457 to 0.461 |
| 4 | norm-c32 | 1048576 | 697599.0 | 317819.7 | 0.458 | 0.453 to 0.466 |
| 4 | norm-c32 | 4194304 | 2911481.0 | 1964656.0 | 0.669 | 0.652 to 0.686 |
| 4 | norm-c64 | 1 | 193.8 | 193.0 | 0.992 | 0.974 to 1.006 |
| 4 | norm-c64 | 2 | 198.4 | 196.6 | 0.989 | 0.971 to 1.012 |
| 4 | norm-c64 | 4 | 200.4 | 198.6 | 0.989 | 0.979 to 1.007 |
| 4 | norm-c64 | 7 | 201.2 | 200.1 | 0.993 | 0.971 to 1.010 |
| 4 | norm-c64 | 16 | 205.1 | 200.5 | 0.977 | 0.966 to 0.992 |
| 4 | norm-c64 | 32 | 214.8 | 202.5 | 0.943 | 0.935 to 0.948 |
| 4 | norm-c64 | 64 | 233.6 | 216.0 | 0.919 | 0.909 to 0.928 |
| 4 | norm-c64 | 65 | 233.7 | 215.3 | 0.923 | 0.901 to 0.936 |
| 4 | norm-c64 | 256 | 358.2 | 266.4 | 0.742 | 0.734 to 0.747 |
| 4 | norm-c64 | 1024 | 850.9 | 469.8 | 0.549 | 0.546 to 0.554 |
| 4 | norm-c64 | 4096 | 2825.9 | 1291.7 | 0.457 | 0.456 to 0.459 |
| 4 | norm-c64 | 65536 | 42725.2 | 17952.4 | 0.421 | 0.417 to 0.424 |
| 4 | norm-c64 | 1048576 | 904126.0 | 722214.0 | 0.812 | 0.770 to 0.840 |
| 4 | norm-c64 | 4194304 | 4027725.0 | 3653604.0 | 0.917 | 0.883 to 0.933 |
| 4 | norm-f32 | 1 | 192.7 | 197.2 | 1.020 | 1.002 to 1.043 |
| 4 | norm-f32 | 2 | 195.2 | 201.3 | 1.027 | 1.019 to 1.048 |
| 4 | norm-f32 | 4 | 197.7 | 203.9 | 1.032 | 1.015 to 1.058 |
| 4 | norm-f32 | 7 | 198.4 | 206.3 | 1.038 | 1.021 to 1.054 |
| 4 | norm-f32 | 16 | 201.7 | 207.0 | 1.030 | 1.009 to 1.055 |
| 4 | norm-f32 | 32 | 209.4 | 204.3 | 0.969 | 0.955 to 0.999 |
| 4 | norm-f32 | 64 | 231.5 | 206.2 | 0.897 | 0.879 to 0.912 |
| 4 | norm-f32 | 65 | 230.6 | 214.2 | 0.932 | 0.915 to 0.943 |
| 4 | norm-f32 | 256 | 353.5 | 238.1 | 0.672 | 0.664 to 0.683 |
| 4 | norm-f32 | 1024 | 848.0 | 358.2 | 0.424 | 0.418 to 0.430 |
| 4 | norm-f32 | 4096 | 2801.6 | 845.3 | 0.301 | 0.299 to 0.304 |
| 4 | norm-f32 | 65536 | 41766.7 | 10430.4 | 0.249 | 0.248 to 0.251 |
| 4 | norm-f32 | 1048576 | 668345.0 | 171752.2 | 0.256 | 0.253 to 0.259 |
| 4 | norm-f32 | 4194304 | 2681982.0 | 945274.0 | 0.350 | 0.343 to 0.357 |
| 4 | norm-f64 | 1 | 200.5 | 205.8 | 1.025 | 0.983 to 1.314 (wide) |
| 4 | norm-f64 | 2 | 201.5 | 204.1 | 1.018 | 0.998 to 1.028 |
| 4 | norm-f64 | 4 | 202.1 | 203.4 | 1.006 | 0.997 to 1.026 |
| 4 | norm-f64 | 7 | 203.3 | 204.9 | 1.007 | 0.993 to 1.028 |
| 4 | norm-f64 | 16 | 203.2 | 205.9 | 1.014 | 1.003 to 1.031 |
| 4 | norm-f64 | 32 | 210.7 | 207.6 | 0.984 | 0.970 to 0.998 |
| 4 | norm-f64 | 64 | 231.7 | 208.5 | 0.903 | 0.888 to 0.921 |
| 4 | norm-f64 | 65 | 231.0 | 215.1 | 0.924 | 0.914 to 0.951 |
| 4 | norm-f64 | 256 | 352.5 | 236.3 | 0.670 | 0.664 to 0.678 |
| 4 | norm-f64 | 1024 | 846.9 | 339.2 | 0.402 | 0.394 to 0.406 |
| 4 | norm-f64 | 4096 | 2814.7 | 769.0 | 0.273 | 0.271 to 0.276 |
| 4 | norm-f64 | 65536 | 42354.8 | 9300.1 | 0.218 | 0.218 to 0.221 |
| 4 | norm-f64 | 1048576 | 696090.5 | 152205.5 | 0.222 | 0.215 to 0.225 |
| 4 | norm-f64 | 4194304 | 2867770.0 | 1688181.0 | 0.585 | 0.570 to 0.598 |
| 4 | session-c64 | 4 | 570.1 | 573.6 | 1.013 | 0.990 to 1.066 |
| 4 | session-c64 | 1024 | 1222.0 | 837.8 | 0.688 | 0.680 to 0.691 |
| 4 | session-c64 | 65536 | 43585.7 | 18631.6 | 0.428 | 0.424 to 0.434 |
| 4 | tiny-f64 | 4 | 214.9 | 217.1 | 1.006 | 0.992 to 1.020 |
| 4 | tiny-f64 | 1024 | 2208.3 | 1005.3 | 0.456 | 0.453 to 0.459 |
| 4 | tiny-f64 | 65536 | 129115.8 | 49601.0 | 0.384 | 0.383 to 0.386 |
| 4 | transposed-f64 | 4 | 2305.1 | 2293.2 | 0.997 | 0.984 to 1.007 |
| 4 | transposed-f64 | 1024 | 10033.9 | 9850.2 | 0.991 | 0.976 to 1.080 (wide) |
| 4 | transposed-f64 | 65536 | 482204.5 | 467364.5 | 0.977 | 0.963 to 1.105 (wide) |

With at most 16 elements the point estimates are 0.97 to 1.04: up to about 8 ns
of a call of 200 ns, mostly for single precision.

## Accuracy of the block length

Relative error of the sum of squares for one entry 1 followed by entries 1e-8,
double precision, standalone program, and its time for 4096 elements in L1.
These numbers chose the block length and are not part of the comparison above.

| sum | 1024 | 65536 | 4194304 | ns |
|---|---:|---:|---:|---:|
| one by one (baseline) | -1.0e-13 | -6.6e-12 | -4.2e-10 | 2752 |
| blocks of 64, compensated | -8.9e-16 | -6.7e-16 | -6.7e-16 | 637 |
| blocks of 128, compensated | -1.6e-15 | -1.6e-15 | -1.6e-15 | 584 |
| blocks of 256, compensated | -3.1e-15 | -3.1e-15 | -3.1e-15 | 483 |
| pairwise, blocks of 128 | -1.6e-15 | -1.6e-15 | -1.6e-15 | 504 |
| every term compensated | 0 | 0 | 0 | 1615 |

## Driver

Built as an example of `tensor4all-core`, run with `RAYON_NUM_THREADS` set.

<details><summary>norm_timing.rs</summary>

```rust
// Timing driver for issue #1973. Prints `threads,case,elements,ns per call`,
// the median over samples.
use num_complex::{Complex32, Complex64};
use std::hint::black_box;
use std::time::Instant;
use tensor4all_core::krylov::{hermitian_krylov_expm_multiply, HermitianKrylovExpmOptions};
use tensor4all_core::{norm_on_session, DynIndex, IdxTensor, TensorContractionLike};
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};

const SAMPLES: usize = 15;

fn sample(mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    f();
    let once = t.elapsed().as_secs_f64().max(1e-8);
    let reps = ((0.0015 / once) as usize).clamp(1, 100_000);
    let mut times: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let t = Instant::now();
            (0..reps).for_each(|_| f());
            t.elapsed().as_secs_f64() * 1e9 / reps as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[SAMPLES / 2]
}

fn tensor(dtype: &str, n: usize, scale: f64) -> IdxTensor {
    let i = vec![DynIndex::new_dyn(n)];
    let re = |k: usize| scale * (k as f64 * 0.37).sin();
    let im = |k: usize| scale * (k as f64 * 0.11).cos();
    let c64 = |k| Complex64::new(re(k), im(k));
    let c32 = |k| Complex32::new(re(k) as f32, im(k) as f32);
    match dtype {
        "f64" => IdxTensor::from_dense(i, (0..n).map(im).collect::<Vec<_>>()),
        "f32" => IdxTensor::from_dense(i, (0..n).map(|k| im(k) as f32).collect::<Vec<_>>()),
        "c64" => IdxTensor::from_dense(i, (0..n).map(c64).collect::<Vec<_>>()),
        _ => IdxTensor::from_dense(i, (0..n).map(c32).collect::<Vec<_>>()),
    }
    .unwrap()
}

fn norm(x: &IdxTensor) -> f64 {
    sample(|| {
        black_box(black_box(x).norm().unwrap());
    })
}

/// The Krylov workload of #1848: exp(t L) v, L the periodic Laplacian.
fn expm(d: usize, t: f64) -> f64 {
    let [i, j, ip] = [0; 3].map(|_| DynIndex::new_dyn(d));
    let mut lap = vec![Complex64::new(0.0, 0.0); d * d];
    for r in 0..d {
        lap[r + d * r] = (-2.0).into();
        lap[r + d * ((r + 1) % d)] = 1.0.into();
        lap[r + d * ((r + d - 1) % d)] = 1.0.into();
    }
    let op = IdxTensor::from_dense(vec![ip.clone(), i.clone()], lap).unwrap();
    let data = tensor("c64", d * d, 1.0).to_vec::<Complex64>().unwrap();
    let v = IdxTensor::from_dense(vec![i.clone(), j], data).unwrap();
    let options = HermitianKrylovExpmOptions {
        max_iter: 40,
        tol: 1e-10,
        ..Default::default()
    };
    sample(|| {
        let result = hermitian_krylov_expm_multiply(
            |x: &IdxTensor| Ok(op.contract_pair(x)?.replaceind(&ip, &i)?),
            Complex64::new(t, 0.0),
            &v,
            &options,
        );
        black_box(result.unwrap());
    })
}

fn main() {
    let threads: usize = std::env::var("RAYON_NUM_THREADS").unwrap().parse().unwrap();
    let show = |case: &str, n: usize, ns: f64| println!("{threads},{case},{n},{ns:.2}");
    for dtype in ["f64", "c64", "f32", "c32"] {
        for n in [
            1,
            2,
            4,
            7,
            16,
            32,
            64,
            65,
            256,
            1024,
            4096,
            65_536,
            1 << 20,
            1 << 22,
        ] {
            show(&format!("norm-{dtype}"), n, norm(&tensor(dtype, n, 1.0)));
        }
    }
    for n in [4, 1024, 65_536] {
        show("tiny-f64", n, norm(&tensor("f64", n, 1e-200)));
        show("huge-c64", n, norm(&tensor("c64", n, 1e200)));
    }
    for d in [2, 32, 256] {
        let data = tensor("f64", d * d, 1.0).to_vec::<f64>().unwrap();
        let x = IdxTensor::from_dense(vec![DynIndex::new_dyn(d), DynIndex::new_dyn(d)], data);
        let x = x.unwrap();
        show("transposed-f64", d * d, norm(&x.permute(&[1, 0]).unwrap()));
        let ns = sample(|| {
            black_box(black_box(&x).isapprox(&x, 0.0, 1e-10).unwrap());
        });
        show("isapprox-f64", d * d, ns);
    }
    let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(threads).unwrap());
    for n in [4, 1024, 65_536] {
        let x = tensor("c64", n, 1.0);
        let ns = context.with_concrete_session(|session| {
            sample(|| {
                black_box(norm_on_session(session, &x).unwrap());
            })
        });
        show("session-c64", n, ns.unwrap());
    }
    for (d, t) in [(16, 5.0), (64, 20.0)] {
        show("krylov-expm-c64", d * d, expm(d, t));
    }
}
```

</details>
