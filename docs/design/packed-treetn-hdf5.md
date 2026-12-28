# Packed HDF5 layout for many TreeTNs

Issue #1795. The schema is written out in the
[HDF5 guide](../book/src/guides/hdf5-serialization.md#many-trees-the-packed-layout)
and in `crates/tensor4all-hdf5/src/packed_treetns.rs`. This document records
why it looks the way it does.

## Problem

`TreeTN` v1 stores every tensor index as two groups, five scalar datasets and
their attributes. A chain of `N` nodes with one site index per node has
`3N - 2` tensor indices, so 600 chains of 60 nodes make 322,200 groups and
606,600 datasets. HDF5 spends its time creating and opening those objects, not
moving tensor values; keeping one file handle open (#1788) does not change that.

## Decisions

| Question | Decision | Reason |
| --- | --- | --- |
| Type and version | New `@type = "PackedTreeTNs"`, `@version = 1` | A batch is not a newer form of one tree. `TreeTN` v1 stays current for single trees, and its readers refuse a packed group by its type. |
| Location | A group path chosen by the caller, not the root | Several batches and other objects share one file. |
| Text | One string table (`u8` bytes, `u64` offsets) holding every distinct text once | Trees of a batch usually repeat their node names. Variable-length strings would save two datasets, but HDF5 then allocates lengths taken from the file before this crate can check them. |
| `Complex64` | Two consecutive `f64` (`re`, `im`) in the one `data` dataset | No compound type, one payload dataset, and one contiguous range per tree even when a tree mixes `f64` and `Complex64` nodes. |
| Indices | One table of distinct (id, dimension, prime level, tags) | A bond is stored once, a common site index once per batch. The dimension is part of the key because `Index` equality ignores it: two trees may hold equal indices of different dimension. |
| Canonical region | One flag per node | It cannot name a node that does not exist, and needs one dataset instead of an offset table plus a node list. |
| Payload position | Offsets per node, no separate lengths | The offsets locate a tree without multiplying all earlier shapes, and each shape is checked against its own range. |
| Edges | Not stored | Recovered from shared indices by `TreeTN::from_tensors`, as in v1. |

## Reading untrusted files

A dataset header can declare any length, and the HDF5 bindings allocate the
declared length before they read. The loader therefore accepts a dataset only
if it is one-dimensional, has the expected element type, and the file stores
exactly `length * element size` bytes for it, which is at most the file size.
Every later allocation is bounded by lengths accepted this way. Offsets must
run from 0 to the length of their target without decreasing, row numbers must
lie inside their table, and every shape must match its stored range; products
use checked arithmetic. All of this precedes the first read of tensor values.

The rule refuses copies rewritten with compression, because their stored size
does not bound the declared length. Compression would need its own limit.

`@type` and `@version` are written last. If writing fails part-way, the group
that remains is refused instead of being read as a shorter batch.

## Limits

- A batch cannot grow; append another batch instead. Growing needs resizable,
  chunked datasets.
- Loading a subset reads all tables, but tensor values of the chosen trees only.
- `load_treetn` and `load_treetns` do not read packed groups. Their names are
  group paths, one tree each; a packed group holds many trees under one path.
