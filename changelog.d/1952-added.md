- `tensor4all-hdf5` adds `append_packed_treetns` and `load_packed_treetns`, which
  store a batch of `TreeTN`s in one HDF5 group of 16 flat datasets instead of
  several HDF5 objects per tensor index (#1952). Use them for tens of trees or
  more; a named subset can be loaded without reading the other trees' values.
  Files written by the existing functions are unchanged and stay readable.
