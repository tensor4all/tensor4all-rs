- `TensorTrain::set_tensor` also clears the recorded canonical form, which it used to
  leave stale (#1395). `TreeTN::adopt_into_in` leaves the network unchanged when it
  fails, and it and `TensorTrain::conj` now keep a canonical form that is still valid.
