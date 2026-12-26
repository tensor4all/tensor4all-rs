- `tensor4all-interpolativeqtt`: the patched constructors (`interpolate_patched_nd`
  and its vector, lane and MPI variants) build and orthogonalize the cores that do
  not depend on the box once per run instead of once per box (#1930). A 3D example
  with 2^8 points per axis takes 5.7 s instead of 24.3 s. The accepted patches and
  their bond dimensions are the same in that example, but the orthogonality center of a
  returned patch is now its last site instead of its first, so core entries differ.
  `TreeTN::compress_chain_on_session` skips its QR sweep for a chain that is already
  recorded as unitary around node 0, and then leaves the center on the last node.
