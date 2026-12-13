- `TreeAciOptions::retain_pivots` (experimental, default `false`) offers an
  edge's current pivots that have left its local candidate grid as extra rows
  and columns of the pivot search, as `TensorCrossInterpolation.jl` does
  without strict nesting (#1273). The cores keep the grid, so a pivot chosen
  among them leaves the bond outside the pivot basis of #1449/#1450; that is
  why it is off by default.
