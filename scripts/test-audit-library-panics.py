#!/usr/bin/env python3
"""Focused tests for the compiler-backed library panic audit."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit-library-panics.py"
TOOL_ENV = "T4A_PANIC_AUDIT_BIN"
TOOL_PACKAGE = "library-panic-audit"


FIXTURE_MANIFEST = """\
[workspace]
members = ["crates/demo"]
resolver = "2"
"""

FIXTURE_PACKAGE = """\
[package]
name = "demo"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[[bin]]
name = "demo-bin"
path = "src/shared.rs"

[features]
default = []
production = []
unrelated = []
"""

FIXTURE_LIB = r'''#![allow(dead_code)]

macro_rules! passthrough {
    ($value:expr) => { $value };
}
macro_rules! dormant_panic {
    () => { panic!("dormant macro"); };
}
macro_rules! safe_local_macro {
    () => { () };
}
mod safe_local_panic {
    macro_rules! panic {
        () => { () };
    }
    pub(crate) use panic;
    pub(crate) fn call() {
        panic!();
    }
}

use std::option::Option as Maybe;
// No renamed panic macro here: the audit refuses the import (unit-tested in Rust).

struct Custom;
impl Custom {
    fn new() -> Self { Self }
    fn unwrap(self) {}
    fn expect(self, _: &str) {}
}

pub trait PublicTrait {
    fn default_assertion(&self) {
        assert!(true);
    }

    fn trait_impl_assertion(&self);
}

impl PublicTrait for Custom {
    fn trait_impl_assertion(&self) {
        assert!(true);
    }
}

impl Custom {
    pub fn inherent_assertion(&self) {
        assert!(true);
    }

    fn private_inherent_assertion(&self) {
        assert!(true);
    }
}

#[allow(clippy::panic, clippy::unwrap_used)]
pub fn forced_warnings(option: Option<bool>) {
    panic!("allow cannot hide this");
    let _ = option.unwrap();
}

pub fn direct(option: Option<bool>) {
    let _ = option.unwrap();
}

pub fn raw_unreachable() {
    unreachable!("production unreachable");
}

pub fn raw_expect(option: Option<bool>) {
    let _ = option.expect("production expect");
}

pub fn aliases(option: Maybe<bool>) {
    let _ = Maybe::unwrap(option);
    core::panic!("path-qualified panic");
}

pub fn local_macro(option: Option<bool>) {
    passthrough!(option.unwrap());
    passthrough!(panic!("invoked macro argument"));
}

pub fn custom_methods() {
    Custom::new().unwrap();
    Custom::new().expect("safe custom method");
    safe_local_macro!();
    safe_local_panic::call();
}

pub fn public_assertions() {
    assert!(true);
    debug_assert!(true);
    assert_eq!(1, 1);
    debug_assert_eq!(1, 1);
}

fn private_assertions() {
    assert!(true);
    debug_assert!(true);
}

pub(crate) fn crate_assertions() {
    assert!(true);
}

pub fn cfg_statement_assertions(value: bool) {
    #[cfg(test)]
    assert!(true);
    #[cfg(test)]
    {
        assert!(true);
    }
    #[cfg(not(test))]
    {
        assert!(true);
    }
    let _ = {
        #[cfg(test)]
        assert!(true);
        #[cfg(not(test))]
        {
            assert!(true);
        }
    };
    match value {
        #[cfg(test)]
        true => assert!(true),
        #[cfg(not(test))]
        false => assert!(true),
        _ => {}
    }
}

#[cfg(target_arch = "definitely-not-this")]
pub fn target_arch_assertion() {
    assert!(true);
}

#[cfg_attr(not(test), cfg_attr(not(test), cfg(test)))]
pub fn nested_cfg_attr_test_only() {
    assert!(true);
}

#[path = "shared.rs"]
mod path_shared;
#[cfg_attr(all(feature = "production", not(test)), path = "feature_selected.rs")]
mod selected;
mod nested;
#[path = "file_level.rs"]
mod file_level;

#[cfg(test)]
pub fn test_only_function() {
    panic!("test function");
    let _ = None::<bool>.unwrap();
}

#[cfg(test)]
mod tests {
    pub fn test_only_module() {
        panic!("test module");
    }
}

#[cfg(feature = "production")]
pub fn feature_production() {
    panic!("all-features production");
}

#[path = "macro_fixture.rs"]
mod macro_fixture;
'''

FIXTURE_SHARED = r'''#[path = "shared/nested.rs"]
mod nested;

pub fn shared_root_assertion() {
    assert!(true);
}

fn main() {
    std::panic!("production binary");
}
'''

FIXTURE_SELECTED = 'pub fn default_selected_assertion() { assert!(true); }\n'
FIXTURE_FEATURE_SELECTED = 'pub fn feature_selected_assertion() { assert!(true); }\n'
FIXTURE_BIN_NESTED = 'pub fn bin_root_assertion() { assert!(true); }\n'
FIXTURE_LIB_NESTED = 'pub fn lib_module_assertion() { assert!(true); }\n'
FIXTURE_MACRO = r'''macro_rules! matcher_only {
    (assert!($($argument:tt)*)) => { () };
}
macro_rules! transcribed_assertion {
    ($assert:ident) => {
        $assert!();
        assert!(true);
    };
}
macro_rules! passthrough_assertion {
    ($value:expr) => { $value };
}
pub fn macro_assertions() {
    passthrough_assertion!(assert!(true));
}
macro_rules! nested_outer {
    () => {
        macro_rules! nested_inner {
            (assert!($value:expr)) => {};
            (_unused:expr) => { assert!(true); };
        }
    };
}
pub fn nested_macro_use() { assert!(true); }
'''
FIXTURE_FILE_LEVEL_TEST = '''#![cfg(test)]
pub fn file_level_test_only() {
    assert!(true);
}
'''


def _build_tool_once() -> None:
    configured = os.environ.get(TOOL_ENV)
    if configured and Path(configured).is_file():
        return
    result = subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--message-format=json-render-diagnostics",
            "-p",
            TOOL_PACKAGE,
        ],
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    wrapper_spec = importlib.util.spec_from_file_location("panic_wrapper", SCRIPT)
    assert wrapper_spec and wrapper_spec.loader
    wrapper = importlib.util.module_from_spec(wrapper_spec)
    wrapper_spec.loader.exec_module(wrapper)
    executable = wrapper._artifact_executable(result.stdout, ROOT)
    assert executable.is_file(), executable
    os.environ[TOOL_ENV] = str(executable)


def _write_fixture(root: Path) -> None:
    files = {
        "Cargo.toml": FIXTURE_MANIFEST,
        "crates/demo/Cargo.toml": FIXTURE_PACKAGE,
        "crates/demo/src/lib.rs": FIXTURE_LIB,
        "crates/demo/src/shared.rs": FIXTURE_SHARED,
        "crates/demo/src/selected.rs": FIXTURE_SELECTED,
        "crates/demo/src/feature_selected.rs": FIXTURE_FEATURE_SELECTED,
        "crates/demo/src/nested.rs": FIXTURE_BIN_NESTED,
        "crates/demo/src/shared/nested.rs": FIXTURE_LIB_NESTED,
        "crates/demo/src/macro_fixture.rs": FIXTURE_MACRO,
        "crates/demo/src/file_level.rs": FIXTURE_FILE_LEVEL_TEST,
        "crates/demo/tests/ignored.rs": 'pub fn ignored() { panic!("integration test"); }\n',
        "crates/demo/examples/ignored.rs": 'fn main() { panic!("example"); }\n',
        "crates/demo/benches/ignored.rs": 'fn main() { panic!("bench"); }\n',
    }
    for relative, source in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _line(source: str, needle: str, occurrence: int = 1) -> int:
    seen = 0
    for number, value in enumerate(source.splitlines(), 1):
        if needle in value:
            seen += 1
            if seen == occurrence:
                return number
    raise AssertionError(f"missing {needle!r}")


def _finding_sort_key(entry: str) -> tuple[str, int, str]:
    path, line, kind = entry.rsplit(":", 2)
    return path, int(line), kind


def _run_audit(
    root: Path,
    baseline: list[str] | None = None,
    configuration: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    baseline_path = root / "baseline.json"
    baseline_path.write_text(json.dumps(baseline or []), encoding="utf-8")
    command = [
        sys.executable,
        str(SCRIPT),
        "--root",
        str(root),
        "--baseline",
        str(baseline_path),
    ]
    command.extend(configuration or [])
    return subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )


def test_dep_info_selects_each_production_source_once() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_fixture(fixture)
        baseline = [
            *[
                f"crates/demo/src/lib.rs:{line}:assert"
                for line in (34, 42, 48, 92, 116, 123, 130, 137)
            ],
            "crates/demo/src/lib.rs:93:debug_assert",
            "crates/demo/src/lib.rs:94:assert_eq",
            "crates/demo/src/lib.rs:95:debug_assert_eq",
            f"crates/demo/src/nested.rs:{_line(FIXTURE_BIN_NESTED, 'assert!(true);')}:assert",
            f"crates/demo/src/shared.rs:{_line(FIXTURE_SHARED, 'assert!(true);')}:assert",
            f"crates/demo/src/shared/nested.rs:{_line(FIXTURE_LIB_NESTED, 'assert!(true);')}:assert",
            f"crates/demo/src/selected.rs:{_line(FIXTURE_SELECTED, 'assert!(true);')}:assert",
        ]
        result = _run_audit(fixture, baseline)

    assert result.returncode == 1, result.stderr
    assert result.stderr.splitlines() == [
        "Audit failed: 14 unbaselined findings, 0 stale baseline entries."
    ]
    findings = result.stdout.splitlines()
    assert findings[: len(baseline)] == [
        f"Baseline matched: {entry}"
        for entry in sorted(baseline, key=_finding_sort_key)
    ]
    allow_panic_line = _line(FIXTURE_LIB, '    panic!("allow cannot hide this");')
    unreachable_line = _line(FIXTURE_LIB, '    unreachable!("production unreachable");')
    expect_line = _line(FIXTURE_LIB, '    let _ = option.expect("production expect");')
    qualified_panic_line = _line(FIXTURE_LIB, '    core::panic!("path-qualified panic");')
    macro_argument_line = _line(FIXTURE_LIB, '    passthrough!(panic!("invoked macro argument"));')
    bin_panic_line = _line(FIXTURE_SHARED, '    std::panic!("production binary");')
    assert findings[len(baseline) :][:14] == [
        f"crates/demo/src/lib.rs:{allow_panic_line}:panic",
        f"crates/demo/src/lib.rs:{_line(FIXTURE_LIB, '    let _ = option.unwrap();', 1)}:unwrap",
        f"crates/demo/src/lib.rs:{_line(FIXTURE_LIB, '    let _ = option.unwrap();', 2)}:unwrap",
        f"crates/demo/src/lib.rs:{unreachable_line}:unreachable",
        f"crates/demo/src/lib.rs:{expect_line}:expect",
        f"crates/demo/src/lib.rs:{_line(FIXTURE_LIB, '    let _ = Maybe::unwrap(option);')}:unwrap",
        f"crates/demo/src/lib.rs:{qualified_panic_line}:panic",
        f"crates/demo/src/lib.rs:{_line(FIXTURE_LIB, '    passthrough!(option.unwrap());')}:unwrap",
        f"crates/demo/src/lib.rs:{macro_argument_line}:panic",
        f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '        assert!(true);')}:assert",
        f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '    passthrough_assertion!(assert!(true));')}:assert",
        f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '            (_unused:expr) => { assert!(true); };')}:assert",
        f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, 'pub fn nested_macro_use() { assert!(true); }')}:assert",
        f"crates/demo/src/shared.rs:{bin_panic_line}:panic",
    ]
    # The call-site report is informational and prints even when empty. The
    # pastable baseline entries follow it, one per unbaselined finding.
    assert findings[len(baseline) :][14] == "invariant_violated call sites: 0"
    assert findings[len(baseline) :][15] == "Unbaselined baseline entries:"
    assert len(findings[len(baseline) :]) == 16 + 14
    assert {finding.rsplit(':', 1)[-1] for finding in findings[len(baseline) :][:14]} >= {
        "panic",
        "unreachable",
        "unwrap",
        "expect",
    }
    assert all("ignored" not in finding for finding in findings)
    assert all("test_only" not in finding for finding in findings)
    assert all("file_level" not in finding for finding in findings)


def test_configuration_selection_audits_its_feature_selection() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_fixture(fixture)
        # This entry cannot match the selected configuration. A configuration
        # audits a subset of the workspace, so unmatched baseline entries are
        # not stale; only newly uncovered findings fail the pass.
        result = _run_audit(
            fixture,
            ["crates/demo/src/lib.rs:999999:assert"],
            [
                "--config-name",
                "production",
                "--package",
                "demo",
                "--no-default-features",
                "--features",
                "production",
            ],
        )
    assert result.returncode == 1, result.stderr
    assert "Audit configuration: `production`" in result.stdout
    assert "Stale baseline:" not in result.stdout
    # Feature-gated production paths are visible only in this configuration.
    production_line = _line(FIXTURE_LIB, '    panic!("all-features production");')
    assert f"crates/demo/src/lib.rs:{production_line}:panic" in result.stdout
    # `cfg_attr` swaps the `selected` module for its feature-selected path.
    assert (
        f"crates/demo/src/feature_selected.rs:{_line(FIXTURE_FEATURE_SELECTED, 'assert!(true);')}:assert"
        in result.stdout
    )


def test_configuration_selection_combines_repeated_features() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_fixture(fixture)
        # Cargo combines repeated --features; the wrapper must not keep only
        # the last one, or `production` would silently go unaudited here.
        result = _run_audit(
            fixture,
            configuration=[
                "--config-name",
                "production",
                "--package",
                "demo",
                "--features",
                "production",
                "--features",
                "unrelated",
            ],
        )
    assert result.returncode == 1, result.stderr
    production_line = _line(FIXTURE_LIB, '    panic!("all-features production");')
    assert f"crates/demo/src/lib.rs:{production_line}:panic" in result.stdout


def test_configuration_selection_requires_a_name_and_known_packages() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_fixture(fixture)
        missing_name = _run_audit(fixture, configuration=["--features", "production"])
        assert missing_name.returncode == 2
        assert "require --config-name" in missing_name.stderr

        no_package = _run_audit(fixture, configuration=["--config-name", "production"])
        assert no_package.returncode == 2
        assert "requires at least one --package" in no_package.stderr

        unknown_package = _run_audit(
            fixture,
            configuration=["--config-name", "production", "--package", "absent"],
        )
        assert unknown_package.returncode == 2
        assert "without production targets under crates/" in unknown_package.stderr


def test_macro_assertion_arguments_and_transcribers_are_reported() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_fixture(fixture)
        result = _run_audit(fixture)
    assert result.returncode == 1, result.stderr
    assert f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '        assert!(true);')}:assert" in result.stdout
    assert f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '    passthrough_assertion!(assert!(true));')}:assert" in result.stdout
    assert f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '    (assert!($($argument:tt)*)) => { () };')}:assert" not in result.stdout
    assert f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '        $assert!();')}:assert" not in result.stdout
    assert f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '            (assert!($value:expr)) => {};')}:assert" not in result.stdout
    assert f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, '            (_unused:expr) => { assert!(true); };')}:assert" in result.stdout
    assert f"crates/demo/src/macro_fixture.rs:{_line(FIXTURE_MACRO, 'pub fn nested_macro_use() { assert!(true); }')}:assert" in result.stdout


def test_unknown_cfg_assertion_is_included_conservatively() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_fixture(fixture)
        entry = "crates/demo/src/lib.rs:137:assert"
        result = _run_audit(fixture, [entry])
    assert result.returncode == 1
    assert f"Baseline matched: {entry}" in result.stdout


def _write_minimal_fixture(root: Path, lib: str) -> None:
    """Write a single-crate fixture with only a lib target and no bin."""
    manifest = '[workspace]\nmembers = ["crates/demo"]\nresolver = "2"\n'
    package = (
        '[package]\n'
        'name = "demo"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        '[lib]\n'
        'crate-type = ["cdylib", "rlib"]\n'
    )
    (root / "Cargo.toml").write_text(manifest, encoding="utf-8")
    lib_path = root / "crates/demo/src/lib.rs"
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    (root / "crates/demo/Cargo.toml").write_text(package, encoding="utf-8")
    lib_path.write_text(lib, encoding="utf-8")


def _write_invariant_fixture(root: Path, lib: str) -> None:
    """Write a fixture at the one path whose invariant panic is sanctioned."""
    manifest = '[workspace]\nmembers = ["crates/tensor4all-tensorbackend"]\nresolver = "2"\n'
    package = (
        '[package]\n'
        'name = "tensor4all-tensorbackend"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        '[lib]\n'
        'crate-type = ["cdylib", "rlib"]\n'
    )
    (root / "Cargo.toml").write_text(manifest, encoding="utf-8")
    lib_path = root / "crates/tensor4all-tensorbackend/src/lib.rs"
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    (root / "crates/tensor4all-tensorbackend/Cargo.toml").write_text(
        package, encoding="utf-8"
    )
    lib_path.write_text(lib, encoding="utf-8")


def test_private_runtime_assertion_only_helpers_are_reported() -> None:
    lib = (
        '#![allow(dead_code)]\n'
        'pub fn api(ok: bool) {\n'
        '    check(ok);\n'
        '}\n\n'
        'fn check(ok: bool) {\n'
        '    assert!(ok);\n'
        '}\n\n'
        'struct Guard;\n'
        'impl Guard {\n'
        '    fn valid(&self, ok: bool) {\n'
        '        debug_assert!(ok)\n'
        '    }\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_minimal_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 1, result.stderr
    assert (
        f"crates/demo/src/lib.rs:{_line(lib, 'assert!(ok);')}:assert" in result.stdout
    )
    assert (
        f"crates/demo/src/lib.rs:{_line(lib, 'debug_assert!(ok)')}:debug_assert"
        in result.stdout
    )
    assert "2 unbaselined findings" in result.stderr


def test_private_literal_only_helpers_are_not_reported() -> None:
    lib = (
        '#![allow(dead_code)]\n'
        'pub fn api() {\n'
        '    check();\n'
        '}\n\n'
        'fn check() { assert!(true); }\n'
        'fn equal() { assert_eq!(1, 1); }\n'
        'fn mixed() {\n'
        '    assert!(true);\n'
        '    debug_assert_eq!(1, 1);\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_minimal_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 0, result.stderr
    assert "Audit passed" in result.stdout


def test_private_cfg_test_helpers_are_excluded() -> None:
    lib = (
        '#![allow(dead_code)]\n'
        '#[cfg(test)]\n'
        'fn check(ok: bool) { assert!(ok); }\n'
        '#[cfg(test)]\n'
        'mod tests {\n'
        '    fn inner(ok: bool) { assert!(ok); }\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_minimal_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 0, result.stderr
    assert "Audit passed" in result.stdout


def test_sanctioned_invariant_panic_is_allowlisted_and_call_sites_reported() -> None:
    lib = (
        'pub fn invariant_violated(context: &str) -> ! {\n'
        '    panic!("{context}")\n'
        '}\n\n'
        'pub fn caller(flag: bool) -> u32 {\n'
        '    if flag {\n'
        '        1\n'
        '    } else {\n'
        '        invariant_violated("bad")\n'
        '    }\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_invariant_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 0, result.stderr
    assert (
        "Sanctioned invariant panic: "
        "crates/tensor4all-tensorbackend/src/lib.rs:2:panic" in result.stdout
    )
    assert "invariant_violated call sites: 1" in result.stdout
    call_line = _line(lib, 'invariant_violated("bad")')
    assert (
        "invariant_violated call site: "
        f"crates/tensor4all-tensorbackend/src/lib.rs:{call_line}"
        in result.stdout
    )


def test_sanctioned_invariant_panic_survives_line_movement() -> None:
    for prefix in ("", "// leading comment\n\n"):
        lib = (
            prefix
            + 'pub fn invariant_violated(context: &str) -> ! {\n'
            '    panic!("{context}")\n'
            '}\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            _write_invariant_fixture(fixture, lib)
            result = _run_audit(fixture)
        assert result.returncode == 0, result.stderr
        assert "Sanctioned invariant panic:" in result.stdout


def test_extra_panic_in_sanctioned_helper_is_not_allowlisted() -> None:
    lib = (
        'pub fn invariant_violated(context: &str) -> ! {\n'
        '    if context.is_empty() {\n'
        '        panic!("empty");\n'
        '    }\n'
        '    panic!("{context}")\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_invariant_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 1, result.stderr
    assert "Sanctioned invariant panic:" not in result.stdout
    # Python 3.10 (CI) cannot nest the f-string's own quote kind: hoist.
    empty_line = _line(lib, 'panic!("empty")')
    context_line = _line(lib, 'panic!("{context}")')
    assert f"crates/tensor4all-tensorbackend/src/lib.rs:{empty_line}:panic" in result.stdout
    assert f"crates/tensor4all-tensorbackend/src/lib.rs:{context_line}:panic" in result.stdout


def test_nested_same_name_function_is_not_sanctioned() -> None:
    lib = (
        'mod inner {\n'
        '    pub fn invariant_violated() -> ! {\n'
        '        panic!("nested")\n'
        '    }\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_invariant_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 1, result.stderr
    assert "Sanctioned invariant panic:" not in result.stdout


def test_comment_and_rustdoc_assertion_text_is_excluded() -> None:
    lib = (
        '#![allow(dead_code)]\n'
        '//! Module doc comment: assert!(true); debug_assert_eq!(1, 1);\n'
        '// Line comment: assert!(true); panic!("not real");\n'
        '/// Function doc comment: assert_eq!(1, 1);\n'
        'pub fn documented(value: usize) -> usize {\n'
        '    //! Inner attribute doc: debug_assert!(true);\n'
        '    assert!(value > 0);\n'
        '    value\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_minimal_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 1, result.stderr
    findings = result.stdout.splitlines()
    # Only the real assertion is reported; comment and rustdoc text is not.
    assert (
        f"crates/demo/src/lib.rs:{_line(lib, 'assert!(value > 0);')}:assert" in findings
    )
    assert all(not finding.endswith(":panic") for finding in findings)
    assert all(not finding.endswith(":assert_eq") for finding in findings)
    assert all(not finding.endswith(":debug_assert") for finding in findings)


def test_private_literal_only_helper_assertions_are_outside_the_surface() -> None:
    # The scanner covers public free functions/methods and trait impls. A
    # private helper is only recorded when its whole body is a single runtime
    # assertion; a literal-only helper like this one stays outside the surface.
    lib = (
        '#![allow(dead_code)]\n'
        'pub fn api() {\n'
        '    helper();\n'
        '}\n\n'
        'fn helper() {\n'
        '    assert!(true);\n'
        '    debug_assert_eq!(1, 1);\n'
        '}\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_minimal_fixture(fixture, lib)
        result = _run_audit(fixture)
    assert result.returncode == 0, result.stderr
    assert "Audit passed" in result.stdout


def test_stale_baseline_entry_fails() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_fixture(fixture)
        result = _run_audit(fixture, ["crates/demo/src/lib.rs:999999:assert"])
    assert result.returncode == 1
    assert (
        "Stale baseline: crates/demo/src/lib.rs:999999:assert" in result.stdout
    )
    assert "1 stale baseline entry" in result.stderr


def test_update_baseline_refuses_in_ci() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        _write_minimal_fixture(fixture, 'pub fn check(ok: bool) { assert!(ok); }\n')
        baseline_path = fixture / "baseline.json"
        baseline_path.write_text("[]", encoding="utf-8")
        environment = dict(os.environ, CI="true")
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--root",
                str(fixture),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=300,
            env=environment,
        )
    # A refused update is a configuration error, like the other tool bails.
    assert result.returncode == 2, result.stderr
    assert "refusing to update" in result.stderr
    assert "in CI" in result.stderr


def test_update_baseline_writes_the_keyed_format() -> None:
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory)
        lib = 'pub fn check(ok: bool) { assert!(ok); }\n'
        _write_minimal_fixture(fixture, lib)
        baseline_path = fixture / "baseline.json"
        baseline_path.write_text(
            json.dumps([f"crates/demo/src/lib.rs:{_line(lib, 'assert!(ok);')}:assert"]),
            encoding="utf-8",
        )
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--root",
                str(fixture),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=300,
            env={key: value for key, value in os.environ.items() if key != "CI"},
        )
        entries = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("- crates/demo/src/lib.rs:1:assert") == 1, result.stdout
    assert len(entries) == 1
    assert entries[0] == {
        "path": "crates/demo/src/lib.rs",
        "kind": "assert",
        "item": "check",
        "index": 0,
        "line": 1,
        "content": "ok",
    }


def test_missing_build_finished_fails_closed() -> None:
    wrapper_spec = importlib.util.spec_from_file_location("panic_wrapper", SCRIPT)
    assert wrapper_spec and wrapper_spec.loader
    wrapper = importlib.util.module_from_spec(wrapper_spec)
    wrapper_spec.loader.exec_module(wrapper)
    artifact = json.dumps(
        {
            "reason": "compiler-artifact",
            "package_id": "path+file:///fixture#library-panic-audit@0.1.0",
            "target": {"name": TOOL_PACKAGE, "kind": ["bin"]},
            "executable": "/tmp/library-panic-audit",
        }
    ).encode() + b"\n"
    try:
        wrapper._artifact_executable(artifact, Path("/tmp"))
    except RuntimeError as error:
        assert "build-finished" in str(error)
    else:
        raise AssertionError("missing build-finished was accepted")


def test_wrapper_discovers_custom_target_artifact() -> None:
    wrapper_spec = importlib.util.spec_from_file_location("panic_wrapper", SCRIPT)
    assert wrapper_spec and wrapper_spec.loader
    wrapper = importlib.util.module_from_spec(wrapper_spec)
    wrapper_spec.loader.exec_module(wrapper)
    with tempfile.TemporaryDirectory() as directory:
        directory_path = Path(directory)
        fake_cargo = directory_path / "cargo"
        artifact = directory_path / "custom-target" / "release" / TOOL_PACKAGE
        artifact.parent.mkdir(parents=True)
        fake_cargo.write_text(
            "#!/bin/sh\n"
            f"touch {artifact}\n"
            "printf '%s\\n' "
            + repr(
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "package_id": "path+file:///fixture#library-panic-audit@0.1.0",
                        "target": {"name": TOOL_PACKAGE, "kind": ["bin"]},
                        "executable": str(artifact),
                    }
                )
            )
            + "; printf '%s\\n' "
            + repr(json.dumps({"reason": "build-finished", "success": True}))
            + "\n",
            encoding="utf-8",
        )
        fake_cargo.chmod(0o755)
        old_path = os.environ.get("PATH")
        old_override = os.environ.pop(TOOL_ENV, None)
        os.environ["PATH"] = f"{directory}{os.pathsep}{old_path or ''}"
        try:
            discovered = wrapper._tool_path(ROOT)
        finally:
            if old_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = old_path
            if old_override is not None:
                os.environ[TOOL_ENV] = old_override
        assert discovered == artifact.resolve()
        for malformed in [b"\xff", b"null\n", b'{"reason":"unknown"}\n']:
            try:
                wrapper._artifact_executable(malformed, directory_path)
            except RuntimeError:
                pass
            else:
                raise AssertionError("malformed Cargo JSON was accepted")


def test_missing_manifest_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        result = _run_audit(Path(directory))
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.startswith("library panic audit configuration error:")


def test_timeout_nesting_leaves_margin_for_ci() -> None:
    wrapper_spec = importlib.util.spec_from_file_location("panic_wrapper", SCRIPT)
    assert wrapper_spec and wrapper_spec.loader
    wrapper = importlib.util.module_from_spec(wrapper_spec)
    wrapper_spec.loader.exec_module(wrapper)
    assert wrapper.BUILD_TIMEOUT_SECONDS == 600
    assert wrapper.AUDIT_TIMEOUT_SECONDS == 1500
    assert wrapper.BUILD_TIMEOUT_SECONDS + wrapper.AUDIT_TIMEOUT_SECONDS < 40 * 60


def test_wrapper_rejects_missing_override() -> None:
    old_override = os.environ.get(TOOL_ENV)
    os.environ[TOOL_ENV] = "/does/not/exist"
    try:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(ROOT)],
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
    finally:
        if old_override is None:
            os.environ.pop(TOOL_ENV, None)
        else:
            os.environ[TOOL_ENV] = old_override
    assert result.returncode == 2
    assert result.stdout == ""
    assert "does not point to a file" in result.stderr


def main() -> int:
    _build_tool_once()
    tests = [
        test_dep_info_selects_each_production_source_once,
        test_configuration_selection_audits_its_feature_selection,
        test_configuration_selection_combines_repeated_features,
        test_configuration_selection_requires_a_name_and_known_packages,
        test_unknown_cfg_assertion_is_included_conservatively,
        test_comment_and_rustdoc_assertion_text_is_excluded,
        test_private_literal_only_helper_assertions_are_outside_the_surface,
        test_private_runtime_assertion_only_helpers_are_reported,
        test_private_literal_only_helpers_are_not_reported,
        test_private_cfg_test_helpers_are_excluded,
        test_sanctioned_invariant_panic_is_allowlisted_and_call_sites_reported,
        test_sanctioned_invariant_panic_survives_line_movement,
        test_extra_panic_in_sanctioned_helper_is_not_allowlisted,
        test_nested_same_name_function_is_not_sanctioned,
        test_stale_baseline_entry_fails,
        test_macro_assertion_arguments_and_transcribers_are_reported,
        test_update_baseline_refuses_in_ci,
        test_update_baseline_writes_the_keyed_format,
        test_timeout_nesting_leaves_margin_for_ci,
        test_missing_build_finished_fails_closed,
        test_wrapper_discovers_custom_target_artifact,
        test_missing_manifest_fails_closed,
        test_wrapper_rejects_missing_override,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} scanner tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
