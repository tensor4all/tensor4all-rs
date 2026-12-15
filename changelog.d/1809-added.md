- `tensor4all-partitionedtreetn`: `OperatorApplication::isometric_measured` and `IsometricNorm`
  (#1797). Each leaf and pass measures `||A x||^2` and is charged `||A x - y||` for the stored
  operator, with no `defect ||x||^2` term; the defect only bounds the amplification between
  product factors. With the proved Fourier defect, splits that `isometric_with_defect` rejects
  pass again, for about 40% more time on the meta#184 Fermi inputs. A leaf whose measurement
  would exceed its memory limit (default 4 GiB) is charged the defect term instead.
  `OperatorApplication::Isometric` gains the field `norm`; `IsometricNorm::Defect`, the default,
  keeps the previous behaviour. `tensor4all-treetn` adds
  `linear_operator_image_norm_squared_on_session`.
