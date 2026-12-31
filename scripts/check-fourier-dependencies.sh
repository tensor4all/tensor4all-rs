#!/usr/bin/env bash
# Check the graph seen by a downstream user. Pass --run to also run the
# Fourier layout and partitioned regression suites and the small patched example.
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p target
consumer=$(mktemp -d "$PWD/target/fourier-consumer.XXXXXX")
trap 'rm -rf -- "$consumer"' EXIT

# Seed registry and git resolutions from the workspace lock. Cargo updates
# this disposable copy for the consumer package and its selected dependencies.
cp Cargo.lock "$consumer/Cargo.lock"
cat > "$consumer/Cargo.toml" <<'EOF'
[package]
name = "fourier-consumer"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]
resolver = "2"

[profile.dev]
debug = 0

[features]
default = ["partitioned"]
partitioned = ["tensor4all-quanticstransform/partitioned"]

[[example]]
name = "patched_fourier"
path = "../../crates/tensor4all-quanticstransform/examples/patched_fourier.rs"

[[test]]
name = "integration"
path = "../../crates/tensor4all-quanticstransform/tests/main.rs"

[dependencies]
num-complex = "0.4"
tensor4all-core = { path = "../../crates/tensor4all-core", default-features = false }
tensor4all-treetn = { path = "../../crates/tensor4all-treetn", default-features = false }
tensor4all-partitionedtreetn = { path = "../../crates/tensor4all-partitionedtreetn", default-features = false }
tensor4all-quanticstransform = { path = "../../crates/tensor4all-quanticstransform", default-features = false }

[dev-dependencies]
# The fixtures build tensors with the context-free API, which needs the
# process-global route (tensor4all-rs#1403); the library graph above does not.
tensor4all-core = { path = "../../crates/tensor4all-core", default-features = false, features = ["global-defaults"] }
tensor4all-tensorbackend = { path = "../../crates/tensor4all-tensorbackend", default-features = false }
tensor4all-treetci = { path = "../../crates/tensor4all-treetci", default-features = false }
tensor4all-interpolativeqtt = { path = "../../crates/tensor4all-interpolativeqtt", default-features = false }
rand = "0.9"
rand_chacha = "0.9"
EOF

manifest="$consumer/Cargo.toml"
# Include fixture-only test dependencies so the checked graph also covers --run.
tree=$(cargo tree --manifest-path "$manifest" --edges normal,build,dev,features --prefix none --color never)
if grep -E '^(tensor4all-simplett v|tensor4all-treetn feature "simplett-bridge")' <<< "$tree"; then
    echo "check-fourier-dependencies: SimpleTT or its TreeTN bridge is enabled" >&2
    exit 1
fi
echo "check-fourier-dependencies: the patched Fourier build has no SimpleTT or TreeTN bridge"

if [[ ${1:-} == --run ]]; then
    build=(--locked --manifest-path "$manifest" --target-dir "${CARGO_TARGET_DIR:-target}")
    cargo test "${build[@]}" --test integration multiaxis_fourier::
    cargo test "${build[@]}" --test integration patched_fourier::
    cargo run "${build[@]}" --example patched_fourier
fi
