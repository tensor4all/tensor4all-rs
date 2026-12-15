- `tensor4all-quanticstransform`: the certified Fourier MPO bound
  (`fourier_operator_error_bound`, and the defect charged by
  `OperatorApplication::isometric_with_defect` and used by
  `OperatorApplication::isometric_measured`) is tighter and stays informative
  up to about 56 bits per axis (`eps < 1e-3`), instead of about 38 (#1798). With
  the default options `eps` is 2.2e-11, 1.4e-9 and 6.6e-8 at 10, 20 and 30 bits
  (before: 6.5e-11, 1.8e-8, 5.1e-6). No value grows, and the signature is
  unchanged. The opt-in charged path therefore accepts some splits it rejected.
