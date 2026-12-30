# tensor4all-capi

> **Paused (tensor4all-rs#1994).** This crate is excluded from the workspace, is
> not built or tested, and may not compile with the current crates. The last
> commit where it was built and tested is
> `077dc248f500b1b225cc462a9a935e486f1e0344` (`fix(treetn): give SRC probe
> vectors a fixed length per site (#1870) (#1871)`, 2026-12-23). To take it up
> again, move `crates/tensor4all-capi` from `exclude` back to `members` in the
> root `Cargo.toml`, repair it against the current crates, and run
> `./scripts/check-capi-header.sh` and the crate tests.

C-compatible FFI interface to the tensor4all Rust library, focused on the
minimal Julia-facing surface.

## Features

- **Index API**: Immutable index handles with full-index equality, hashing, and prime-level transforms
- **Tensor API**: Dense, diagonal, and structured `f64` / `Complex64` construction, payload export, dense export, and contraction
- **TreeTN API**: General tree tensor network accessors and core operations
- **QTT layout API**: Canonical binary QTT layout descriptors for transform materialization
- **Generated C header**: `include/tensor4all_capi.h` for downstream bindings
- **Error handling**: `enum t4a_status_code + out` constructors/clones plus `t4a_last_error_message`
- **Panic safety**: All exported functions catch Rust panics at the FFI boundary

## API Conventions

- Opaque pointers with lifecycle management (`*_new(..., out)`, `*_release`, `*_clone(..., out)`)
- Status codes: `T4A_SUCCESS`, `T4A_NULL_POINTER`, `T4A_INVALID_ARGUMENT`, etc.
- Column-major data layout for dense logical tensor data and compact payload buffers
- Complex buffers use interleaved doubles: `[re, im, re, im, ...]`

## Example (C)

```c
/* Create a tagged index with explicit plev. */
struct t4a_index *idx = NULL;
t4a_index_new(2, "Site", 0, &idx);

/* Construct a dense tensor in column-major order. */
double data[] = {1.0, 2.0};
struct t4a_tensor *tensor = NULL;
const struct t4a_index *indices[] = {idx};
t4a_tensor_new_dense_f64(1, indices, data, 2, &tensor);

/* Release objects */
t4a_tensor_release(tensor);
t4a_index_release(idx);
```

## Regenerating the Header

```bash
python3 scripts/generate-capi-header.py
```

Use `./scripts/check-capi-header.sh` from the repository root to verify the
pinned cbindgen version, generated-header freshness, and C/C++ compilation.

## License

MIT License
