#!/usr/bin/env python3
"""Check crate-boundary and dev-dependency-cycle rules mechanically.

Rules enforced here:

1. Normal ``tenferro-*`` dependencies are allowed only in
   ``tensor4all-tensorbackend`` (the single sanctioned tenferro route),
   plus exact temporary exception tuples for the current core, simplett,
   and treetci dependencies. A new tuple, an unsanctioned crate,
   a dependency beyond a crate's tuple, or a stale tuple all fail.
2. Dev-dependency cycles are rejected with the full cycle path, e.g.
   a dev-depends on ``tensorci`` while ``tensorci`` depends on ``a``.
3. A crate may dev-depend on itself only if it is listed in
   ``SELF_FEATURE_DEV_DEPENDENCIES``, and then its sources must never name the
   crate by its own extern path (``tensor4all_core::`` inside core), so the
   unit-test build and the linked library never meet as two type identities.
4. Only ``tensor4all-core`` may name a tensorbackend bridge item
   (``BRIDGE_ITEMS``: the raw tenferro bridge functions and types, ``Storage``
   and its low-level helpers) through a ``tensor4all_tensorbackend::`` path.
   Everything else goes through core's high-level API (tensor4all-rs#1380).
   The Cargo-level rule 1 cannot see this reach-through, since every crate
   already depends on tensorbackend. Existing sites are pinned per file and
   item in ``BRIDGE_BASELINE``, which may only shrink: a new site and a stale
   pin both fail. ``--update-baseline`` rewrites it and refuses CI, and growth unless
   ``--allow-growth`` is given.

Dev-dependencies on tenferro-* are permitted (test fixtures). The Cargo.toml
parser is stdlib-only (tomllib requires Python 3.11, while CI's runner python3
is 3.10) and understands the bare ``name = value`` forms plus
``name = { package = "..." }`` renames used in this workspace.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TENSORBACKEND = "tensor4all-tensorbackend"

# Approved exceptions: normal tenferro deps permitted outside the
# tensorbackend route. These encode the sanctioned tenferro-backed abstractions
# per the architecture rules (use tensorbackend and established tenferro-backed
# abstractions rather than local dense/linalg implementations):
# - tensor4all-core: eager autodiff integration (tenferro-ad EagerTensor
#   reverse-mode graph, tenferro-einsum AD einsum, tenferro-linalg eager
#   full-piv-LU) and the DType/tensor interop used by the native eager path;
#   the tensorbackend crate cannot host the AD layer.
# - tensor4all-simplett: the tensor abstraction layer (tenferro-tensor
#   Tensor/TypedTensor/TensorScalar) used by MPO/TT construction; einsum
#   subscripts go through tensorbackend's `einsum_native_subscripts`. Routing every tensor op through tensorbackend would create a
#   circular dependency.
# - tensor4all-treetci: tenferro-linalg LinalgBackend + tenferro-tensor for
#   materializing TreeTN site tensors during cross-interpolation assembly.
# Tuples are exact: adding a dependency to the tuple, or keeping the tuple when
# the crate drops the dependency, both fail.
TENFERRO_EXCEPTIONS: dict[str, frozenset[str]] = {
    "tensor4all-core": frozenset(
        {"tenferro-ad", "tenferro-einsum", "tenferro-linalg", "tenferro-tensor"}
    ),
    "tensor4all-simplett": frozenset({"tenferro-tensor"}),
    "tensor4all-treetci": frozenset({"tenferro-linalg", "tenferro-tensor"}),
}


# Crates whose dev-dependency on themselves only turns on a feature for their
# own tests, doctests and benches. Cargo has no dev-only features, and a helper
# crate would form a real dev cycle, so `tensor4all-core` and
# `tensor4all-treersi` enable `global-defaults` this way (tensor4all-rs#1403).
# The hazard a dev cycle carries, two builds of one crate meeting in a test, is
# excluded mechanically by rule 3's source scan.
SELF_FEATURE_DEV_DEPENDENCIES: frozenset[str] = frozenset(
    {"tensor4all-core", "tensor4all-treersi"}
)

# Lines that are comments (including doc comments, whose examples link the
# library once and are therefore safe) are not scanned.
_COMMENT_LINE_RE = re.compile(r"^\s*//")

# Rule 4: the tensorbackend items only tensor4all-core may name. They are the
# raw tenferro bridge (native-tensor conversions, einsum entry points, their
# plan, input and error types) and the low-level `Storage` layer. Scalar and
# layout vocabulary that core's public API also speaks (`StorageScalar`,
# `StorageKind`, `TensorElement`, `Matrix`, the contexts and the `explicit`
# frontend) is not listed.
BRIDGE_ITEMS: frozenset[str] = frozenset(
    {
        # tenferro bridge
        "BridgeError",
        "NativeEinsumPlan",
        "NativeTensorReadInput",
        "conj_native_tensor",
        "dense_native_tensor_from_col_major",
        "dense_native_tensor_from_col_major_owned",
        "dense_native_tensor_read_input_from_col_major",
        "diag_native_tensor_from_col_major",
        "einsum_native_subscripts",
        "einsum_native_tensor_reads",
        "einsum_native_tensor_reads_in",
        "einsum_native_tensors",
        "einsum_native_tensors_in",
        "einsum_native_tensors_owned",
        "einsum_native_tensors_owned_in",
        "native_tensor_primal_to_dense_col_major",
        "native_tensor_primal_to_diag",
        "print_and_reset_native_einsum_profile",
        "qr_native_tensor",
        "reset_native_einsum_profile",
        "storage_from_payload_native",
        "storage_payload_native",
        "storage_payload_native_read_input",
        "storage_to_native_tensor",
        # the compact-payload contraction seam core's structured contraction
        # runs on (#1380); its plan and layout types are metadata, not listed
        "CompactPayload",
        "contract_structured",
        # low-level storage layer
        "NonfiniteFlags",
        "Storage",
        "StorageError",
        "StorageResult",
        "StructuredStorage",
        "SumFromStorage",
        "scale_target_dtype",
    }
)
# Crates allowed to name bridge items: the owner and its one sanctioned consumer.
BRIDGE_OWNERS: frozenset[str] = frozenset({"tensor4all-tensorbackend", "tensor4all-core"})
BRIDGE_SCAN_ROOTS: tuple[str, ...] = ("crates", "tests", "benchmarks", "docs/tutorial-code")
BRIDGE_BASELINE = Path("scripts/tensorbackend-bridge-sites-baseline.json")
_BRIDGE_EXTERN = "tensor4all_tensorbackend"
_ALIAS_RE = re.compile(r"\buse\s+" + _BRIDGE_EXTERN + r"\s+as\s+([A-Za-z_]\w*)\s*;")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")


def check_self_dev_dependencies(manifests: list[Path]) -> list[str]:
    """Return violations of rule 3 (self dev-dependencies)."""
    violations: list[str] = []
    for manifest in manifests:
        name = package_name(manifest)
        _normal, dev = parse_dependencies(manifest)
        if name not in dev:
            continue
        if name not in SELF_FEATURE_DEV_DEPENDENCIES:
            violations.append(
                f"{name} dev-depends on itself; only "
                f"{sorted(SELF_FEATURE_DEV_DEPENDENCIES)} may (feature-only self edge)"
            )
            continue
        extern = name.replace("-", "_") + "::"
        for source in sorted((manifest.parent / "src").rglob("*.rs")):
            for number, line in enumerate(
                source.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if extern in line and not _COMMENT_LINE_RE.match(line):
                    relative = source.relative_to(manifest.parent.parent.parent)
                    violations.append(
                        f"{relative}:{number}: {name} dev-depends on itself, so its "
                        f"sources must not name `{extern}` (a second type identity "
                        "in unit tests)"
                    )
    return violations


def _strip_plain_comments(text: str) -> str:
    """Drop ``//`` comments but keep doc-comment text (``///``, ``//!``).

    A doc example in another crate that names a bridge item teaches the
    reach-through as much as code does, so it counts. Block comments are rare
    here and are not stripped.
    """
    kept = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("///") or stripped.startswith("//!"):
            kept.append(stripped[3:])
            continue
        position = line.find("//")
        kept.append(line if position < 0 else line[:position])
    return "\n".join(kept)


def _path_tail(text: str, start: int) -> str:
    """Return the path after ``prefix::`` at ``start``: one segment chain or a
    brace group with its nested groups."""
    if start < len(text) and text[start] == "{":
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    return text[start : end + 1]
        return text[start:]
    match = re.match(r"[A-Za-z_][\w:]*(?:::\{)?", text[start:])
    if match is None:
        return ""
    tail = match.group(0)
    if tail.endswith("{"):
        # `a::b::{...}`: include the brace group.
        return tail[:-1] + _path_tail(text, start + len(tail) - 1)
    return tail


def bridge_sites_in(text: str) -> Counter:
    """Count bridge items named through ``tensor4all_tensorbackend::`` paths
    (or an alias of the crate) in one Rust source."""
    code = _strip_plain_comments(text)
    prefixes = [_BRIDGE_EXTERN, *_ALIAS_RE.findall(code)]
    found: Counter = Counter()
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, prefixes)) + r")::")
    for match in pattern.finditer(code):
        for token in _IDENT_RE.findall(_path_tail(code, match.end())):
            if token in BRIDGE_ITEMS:
                found[token] += 1
    return found


def _owning_crate(relative: Path) -> str | None:
    parts = relative.parts
    if len(parts) >= 2 and parts[0] == "crates":
        return parts[1]
    return None


def scan_bridge_sites(root: Path) -> Counter:
    """Return ``{(path, item): count}`` for every Rust source outside the
    bridge owners: the workspace crates, the isolated ``tests/`` workspaces,
    the benchmark crate and the tutorial code."""
    sites: Counter = Counter()
    for top in BRIDGE_SCAN_ROOTS:
        base = root / top
        if not base.is_dir():
            continue
        for source in sorted(base.rglob("*.rs")):
            relative = source.relative_to(root)
            if "target" in relative.parts:
                continue
            if _owning_crate(relative) in BRIDGE_OWNERS:
                continue
            for item, count in bridge_sites_in(
                source.read_text(encoding="utf-8")
            ).items():
                sites[(relative.as_posix(), item)] += count
    return sites


def load_bridge_baseline(path: Path) -> Counter:
    if not path.exists():
        return Counter()
    entries = json.loads(path.read_text(encoding="utf-8"))
    baseline: Counter = Counter()
    for entry in entries:
        baseline[(entry["path"], entry["item"])] += int(entry["count"])
    return baseline


def render_bridge_baseline(sites: Counter) -> str:
    lines = [
        json.dumps({"path": path, "item": item, "count": count})
        for (path, item), count in sorted(sites.items())
    ]
    if not lines:
        return "[]\n"
    return "[\n  " + ",\n  ".join(lines) + "\n]\n"


def check_bridge_sites(root: Path) -> list[str]:
    """Return violations of rule 4 against the pinned baseline."""
    current = scan_bridge_sites(root)
    baseline = load_bridge_baseline(root / BRIDGE_BASELINE)
    violations: list[str] = []
    for key in sorted(set(current) | set(baseline)):
        have, pinned = current[key], baseline[key]
        path, item = key
        if have > pinned:
            violations.append(
                f"{path}: names tensorbackend bridge item `{item}` {have} time(s), "
                f"baseline pins {pinned}; only tensor4all-core may name it. Use "
                "core's high-level API, or add the missing seam to core (#1380)"
            )
        elif have < pinned:
            violations.append(
                f"{path}: stale bridge baseline entry `{item}`: baseline pins "
                f"{pinned}, {have} found; shrink it with "
                "`python3 scripts/check-crate-boundaries.py --update-baseline`"
            )
    return violations


def update_bridge_baseline(root: Path, allow_growth: bool = False) -> int:
    if os.environ.get("CI"):
        print("crate-boundary check: --update-baseline refuses to run in CI",
              file=sys.stderr)
        return 2
    current = scan_bridge_sites(root)
    baseline = load_bridge_baseline(root / BRIDGE_BASELINE)
    grown = sorted(key for key in current if current[key] > baseline[key])
    if grown and not allow_growth:
        for path, item in grown:
            print(f"crate-boundary check: refusing to record new bridge site "
                  f"`{item}` in {path}", file=sys.stderr)
        print("Remove the new site. Recording new debt needs --allow-growth and a "
              "justification in the PR.", file=sys.stderr)
        return 1
    target = root / BRIDGE_BASELINE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_bridge_baseline(current), encoding="utf-8")
    print(f"crate-boundary check: wrote {BRIDGE_BASELINE} "
          f"({sum(current.values())} pinned bridge sites)")
    return 0


def _exceptions_from_env() -> dict[str, frozenset[str]]:
    """Test seam: allow the self-tests to override the exception map.

    Format: ``crate:dep1,dep2;crate2:dep3``. Never set in CI.
    """
    import os

    raw = os.environ.get("T4A_TEST_TENFERRO_EXCEPTIONS")
    if raw is None:
        # Production runs use the built-in map.
        return TENFERRO_EXCEPTIONS
    result: dict[str, frozenset[str]] = {}
    for entry in raw.split(";"):
        if not entry.strip():
            continue
        crate, _, deps = entry.partition(":")
        result[crate.strip()] = frozenset(deps.split(","))
    return result


EXCEPTIONS = _exceptions_from_env()


def crate_manifests(root: Path) -> list[Path]:
    return sorted((root / "crates").glob("*/Cargo.toml"))


def package_name(manifest: Path) -> str:
    text = manifest.read_text(encoding="utf-8")
    match = re.search(r'^\s*name\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise ValueError(f"no package name in {manifest}")
    return match.group(1)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def parse_dependencies(manifest: Path) -> tuple[set[str], set[str]]:
    """Return (normal, dev) dependency package names (renames resolved).

    Handles bare ``name = value`` lines, the ``name.workspace`` shorthand,
    ``name = { package = "..." }`` renames, ``[dependencies.name]`` and
    target-specific ``[target.'cfg(...)'.dependencies]`` sub-tables (with an
    optional ``package`` attribute), and quoted dependency keys.
    """
    text = manifest.read_text(encoding="utf-8")
    normal: set[str] = set()
    dev: set[str] = set()
    section: str | None = None
    pending: str | None = None

    def commit() -> None:
        nonlocal pending
        if pending is not None:
            if section == "dependencies":
                normal.add(pending)
            elif section == "dev-dependencies":
                dev.add(pending)
            pending = None

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            commit()
            name = stripped[1:-1].strip()
            if name == "dependencies":
                section = "dependencies"
            elif name.startswith("dependencies."):
                # ``[dependencies.name]`` sub-table.
                section = "dependencies"
                pending = _unquote(name[len("dependencies."):])
            elif name.endswith(".dependencies"):
                # Target-specific ``[target.'cfg'.dependencies]`` table:
                # its dependency lines are bare entries, no single pending key.
                section = "dependencies"
            elif name == "dev-dependencies":
                section = "dev-dependencies"
            elif name.startswith("dev-dependencies."):
                section = "dev-dependencies"
                pending = _unquote(name[len("dev-dependencies."):])
            elif name.endswith(".dev-dependencies"):
                section = "dev-dependencies"
            else:
                section = "other"
            continue
        if section not in ("dependencies", "dev-dependencies"):
            continue
        match = re.match(r"^(?:\"([^\"]+)\"|'([^']+)'|([A-Za-z0-9_\-]+))\s*[=.]", stripped)
        if match is None:
            continue
        key = _unquote(match.group(1) or match.group(2) or match.group(3))
        if key in {"version", "path", "package", "features", "default-features",
                   "optional", "workspace", "registry", "git", "branch", "tag", "rev"}:
            # Attribute lines inside a dep sub-table, not a dependency itself.
            if key == "package" and pending is not None:
                package_match = re.search(r"package\s*=\s*[\"']([^\"']+)[\"']", stripped)
                if package_match is not None:
                    if section == "dependencies":
                        normal.add(package_match.group(1))
                    else:
                        dev.add(package_match.group(1))
                    pending = None
            continue
        package_match = re.search(r"package\s*=\s*[\"']([^\"']+)[\"']", stripped)
        real = package_match.group(1) if package_match else key
        if section == "dependencies":
            normal.add(real)
        else:
            dev.add(real)
    commit()
    return normal, dev


def check_tenferro_boundaries(manifests: list[Path]) -> list[str]:
    violations: list[str] = []
    discovered = {package_name(manifest) for manifest in manifests}
    for crate in sorted(set(EXCEPTIONS) - discovered):
        violations.append(
            f"{crate}: stale tenferro exception tuple {sorted(EXCEPTIONS[crate])}; "
            "no crate of that name exists under crates/ (remove the exception)"
        )
    for manifest in manifests:
        name = package_name(manifest)
        if name == TENSORBACKEND:
            continue
        normal, _ = parse_dependencies(manifest)
        actual = {dep for dep in normal if dep.startswith("tenferro-")}
        expected = EXCEPTIONS.get(name, frozenset())
        if actual == expected:
            continue
        if not expected:
            violations.append(
                f"{name}: normal tenferro dependencies {sorted(actual)} are "
                f"not allowed; only {TENSORBACKEND} may name tenferro-* (no "
                "exception tuple exists)"
            )
        elif not actual:
            violations.append(
                f"{name}: stale tenferro exception tuple {sorted(expected)}; "
                "the crate has no normal tenferro dependencies (remove the exception)"
            )
        elif actual < expected:
            missing = sorted(expected - actual)
            violations.append(
                f"{name}: stale tenferro exception tuple lists {missing} which "
                f"the crate no longer depends on; shrink the exception to {sorted(actual)}"
            )
        else:
            extra = sorted(actual - expected)
            violations.append(
                f"{name}: normal tenferro dependencies {extra} exceed the "
                f"sanctioned exception tuple {sorted(expected)}"
            )
    return violations


def find_dev_dependency_cycles(manifests: list[Path]) -> list[str]:
    """Return formatted cycles that contain at least one dev-dependency edge."""
    names = {package_name(manifest) for manifest in manifests}
    adjacency: dict[str, list[tuple[str, str]]] = {name: [] for name in names}
    for manifest in manifests:
        name = package_name(manifest)
        normal, dev = parse_dependencies(manifest)
        for dep in sorted(dep for dep in normal if dep in names):
            adjacency[name].append((dep, "normal"))
        # A self edge is rule 3's, not a cycle between two crates.
        for dep in sorted(dep for dep in dev if dep in names and dep != name):
            adjacency[name].append((dep, "dev"))

    reported: set[tuple[str, ...]] = set()
    cycles: list[str] = []

    def dfs(node: str, path: list[str], kinds: list[str], on_path: set[str]) -> None:
        for dep, kind in adjacency[node]:
            if dep in on_path:
                start = path.index(dep)
                cycle = path[start:] + [dep]
                kinds_cycle = kinds[start:] + [kind]
                # Pure-normal cycles cannot exist in a Cargo workspace and are
                # not our concern; only cycles containing a dev edge are
                # rejected, so a dev-containing cycle is never suppressed by
                # a same-node-set pure-normal cycle.
                if "dev" not in kinds_cycle:
                    continue
                key = tuple(sorted(cycle))
                if key in reported:
                    continue
                reported.add(key)
                segments = [
                    f"{cycle[i]} -> {cycle[i + 1]}({kinds_cycle[i]})"
                    for i in range(len(cycle) - 1)
                ]
                cycles.append("  ".join(segments))
                continue
            if dep in path:
                continue
            dfs(dep, path + [dep], kinds + [kind], on_path | {dep})

    for name in sorted(names):
        dfs(name, [name], [], {name})
    return sorted(cycles)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", type=Path, default=ROOT)
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite the rule-4 bridge baseline; refuses growth and CI",
    )
    parser.add_argument(
        "--allow-growth",
        action="store_true",
        help="with --update-baseline, record new sites; the growth must be "
        "justified in the PR",
    )
    args = parser.parse_args()
    root = args.root_dir.resolve()
    if args.update_baseline:
        return update_bridge_baseline(root, args.allow_growth)
    manifests = crate_manifests(root)
    violations = [
        *check_tenferro_boundaries(manifests),
        *find_dev_dependency_cycles(manifests),
        *check_self_dev_dependencies(manifests),
        *check_bridge_sites(root),
    ]
    if violations:
        print("crate-boundary check failed:", file=sys.stderr)
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        return 1
    print("crate-boundary-ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
