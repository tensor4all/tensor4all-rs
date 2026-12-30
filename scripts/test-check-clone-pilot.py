#!/usr/bin/env python3
"""Tests for the duplicated-Rust-block pilot (tensor4all/tensor4all-rs#1992)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

SCRIPT = Path(__file__).with_name("check-clone-pilot.py")
SPEC = importlib.util.spec_from_file_location("check_clone_pilot", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

FIXTURES = Path(__file__).with_name("fixtures") / "clone-pilot"


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.stdout.strip()


def commit_tree(repo: Path, tree: Path, message: str) -> str:
    for item in repo.iterdir():
        if item.name == ".git":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    for item in tree.iterdir():
        target = repo / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    git(repo, "add", "-A")
    git(
        repo,
        "-c",
        "user.name=clone-pilot-test",
        "-c",
        "user.email=clone-pilot-test@example.invalid",
        "commit",
        "-q",
        "-m",
        message,
    )
    return git(repo, "rev-parse", "HEAD")


def analyze_fixture(name: str, min_tokens: int = 20):
    with tempfile.TemporaryDirectory(prefix="clone-pilot-test-") as tmp:
        repo = Path(tmp) / "repo"
        repo.mkdir()
        git(repo, "init", "-q")
        base = commit_tree(repo, FIXTURES / name / "base", "base")
        head = commit_tree(repo, FIXTURES / name / "head", "head")
        return MODULE.analyze(repo, base, head, min_tokens)


def analyze_sources(
    base_files: dict[str, str], head_files: dict[str, str], min_tokens: int = 20
):
    with tempfile.TemporaryDirectory(prefix="clone-pilot-src-") as tmp:
        repo = Path(tmp) / "repo"
        repo.mkdir()
        git(repo, "init", "-q")

        def commit_sources(files: dict[str, str], message: str) -> str:
            for item in repo.iterdir():
                if item.name == ".git":
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
            for relative, text in files.items():
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            git(repo, "add", "-A")
            git(
                repo,
                "-c",
                "user.name=clone-pilot-test",
                "-c",
                "user.email=clone-pilot-test@example.invalid",
                "commit",
                "-q",
                "-m",
                message,
            )
            return git(repo, "rev-parse", "HEAD")

        base = commit_sources(base_files, "base")
        head = commit_sources(head_files, "head")
        return MODULE.analyze(repo, base, head, min_tokens)


class TokenizerTests(unittest.TestCase):
    def test_comments_ignored_and_comment_syntax_in_literals_preserved(self) -> None:
        source = (
            "// line comment\n"
            "/* outer /* nested */ still comment */\n"
            'let text = "// not a comment /* nor this */";\n'
            'let raw = r#"// raw /* still literal */"#;\n'
            "let byte = b'/';\n"
            "fn f<'a>(x: &'a str) {}\n"
        )
        interner = MODULE.TokenInterner()
        ids, start_lines, _end_lines = MODULE.tokenize(source, interner)
        texts = {token_id: text for text, token_id in interner._ids.items()}
        tokens = [texts[token_id] for token_id in ids]
        self.assertIn('"// not a comment /* nor this */"', tokens)
        self.assertIn('r#"// raw /* still literal */"#', tokens)
        self.assertIn("b'/'", tokens)
        self.assertIn("'a", tokens)
        self.assertNotIn("line", tokens)
        self.assertNotIn("nested", tokens)
        # The first code token is on line 3: comments were removed, lines kept.
        self.assertEqual(start_lines[0], 3)

    def test_comment_or_formatting_edit_keeps_tokens_equal(self) -> None:
        interner = MODULE.TokenInterner()
        first = "fn f(x: u32) -> u32 { /* old */ x + 1 }\n"
        second = "// new comment\nfn f( x : u32 )->u32{\n    x+1\n}\n"
        ids_a, _, _ = MODULE.tokenize(first, interner)
        ids_b, _, _ = MODULE.tokenize(second, interner)
        self.assertEqual(list(ids_a), list(ids_b))


class ExtensionTests(unittest.TestCase):
    def _files(self, lengths: list[int]):
        starts: list[int] = []
        files: list[MODULE.FileSpan] = []
        total = 0
        for index, length in enumerate(lengths):
            starts.append(total)
            files.append(
                MODULE.FileSpan(f"f{index}.rs", "", total, total + length, False)
            )
            total += length
        return starts, files

    def test_extend_pair_left_and_right_from_middle_and_end_seeds(self) -> None:
        starts, files = self._files([10, 10])
        tokens = array("I", list(range(10)) + list(range(10)))
        self.assertEqual(
            MODULE.extend_pair(tokens, starts, files, 1, 11, 3), (0, 10, 10)
        )
        self.assertEqual(
            MODULE.extend_pair(tokens, starts, files, 7, 17, 3), (0, 10, 10)
        )

    def test_extend_pair_stops_at_mismatch_after_seed(self) -> None:
        starts, files = self._files([7, 7])
        tokens = array("I", [0, 1, 2, 3, 88, 5, 6, 0, 1, 2, 3, 99, 5, 6])
        self.assertEqual(
            MODULE.extend_pair(tokens, starts, files, 1, 8, 3), (0, 7, 4)
        )

    def test_analyze_extends_to_full_31_token_match(self) -> None:
        block = (
            "fn f() {\n"
            "    let a0 = 0;\n"
            "    let a1 = 1;\n"
            "    let a2 = 2;\n"
            "    let a3 = 3;\n"
            "    let a4 = 4;\n"
            "}\n"
        )
        result = analyze_sources(
            {"crates/demo/src/a.rs": block},
            {"crates/demo/src/a.rs": block, "crates/demo/src/b.rs": block},
            min_tokens=30,
        )
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual(finding.length, 31)
        self.assertEqual((finding.base_count, finding.head_count), (1, 2))

    def test_collapse_rechecks_added_run_and_updates_head_count(self) -> None:
        x = " ".join(f"x{index}" for index in range(10))
        y = " ".join(f"y{index}" for index in range(10))
        base = {
            "crates/demo/src/a.rs": x,
            "crates/demo/src/b.rs": x,
            "crates/demo/src/d.rs": f"{x} {y}",
        }
        head = dict(base)
        head["crates/demo/src/c.rs"] = f"{x} {y}"
        result = analyze_sources(base, head, min_tokens=10)
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual(finding.length, 20)
        self.assertEqual((finding.base_count, finding.head_count), (1, 2))
        locations = [
            result.tree.location(pos, finding.length) for pos in finding.head_locs
        ]
        self.assertEqual(
            locations,
            [
                "`crates/demo/src/c.rs:1` (production)",
                "`crates/demo/src/d.rs:1` (production)",
            ],
        )

    def test_periodic_block_uses_non_overlapping_counts_on_both_sides(self) -> None:
        period = "x += 1; "
        base = {"crates/demo/src/a.rs": period * 6}
        head = {
            "crates/demo/src/a.rs": period * 6,
            "crates/demo/src/b.rs": period * 4,
        }
        result = analyze_sources(base, head, min_tokens=20)
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual(finding.length, 20)
        self.assertEqual((finding.base_count, finding.head_count), (1, 2))
        locations = [
            result.tree.location(pos, finding.length) for pos in finding.head_locs
        ]
        self.assertEqual(
            locations,
            [
                "`crates/demo/src/a.rs:1` (production)",
                "`crates/demo/src/b.rs:1` (production)",
            ],
        )


class FixtureTests(unittest.TestCase):
    def test_new_copy_of_old_code(self) -> None:
        result = analyze_fixture("new_copy_of_old_code")
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual((finding.base_count, finding.head_count), (1, 2))
        report = MODULE.format_report(result, 10)
        self.assertIn("72 tokens", report)
        self.assertIn("new copy of a block already at the merge base (1 there, 2 now)", report)
        self.assertIn("`crates/demo/src/a.rs:1-10` (production)", report)
        self.assertIn("`crates/demo/tests/copy.rs:1-10` (test)", report)

    def test_two_new_copies(self) -> None:
        result = analyze_fixture("two_new_copies")
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual((finding.base_count, finding.head_count), (0, 2))
        report = MODULE.format_report(result, 10)
        self.assertIn("new duplicate block: no copy existed at the merge base", report)
        self.assertIn("crates/demo/src/a.rs", report)
        self.assertIn("crates/demo/src/b.rs", report)

    def test_three_new_copies_collapse_to_one_finding(self) -> None:
        result = analyze_fixture("three_new_copies")
        self.assertEqual(len(result.findings), 1)
        finding = result.findings[0]
        self.assertEqual(finding.head_count, 3)
        self.assertEqual(len(finding.head_locs), 3)
        report = MODULE.format_report(result, 10)
        self.assertEqual(report.count("### 1."), 1)
        self.assertIn("crates/demo/src/a.rs", report)
        self.assertIn("crates/demo/src/b.rs", report)
        self.assertIn("crates/demo/src/c.rs", report)

    def test_move_is_not_reported(self) -> None:
        result = analyze_fixture("move")
        self.assertEqual(result.findings, [])

    def test_unrelated_edits_to_existing_clones_are_not_reported(self) -> None:
        result = analyze_fixture("unrelated_edits_to_existing_clones")
        self.assertEqual(result.findings, [])

    def test_formatting_and_comment_only_edits_are_not_reported(self) -> None:
        result = analyze_fixture("formatting_and_comments")
        self.assertEqual(result.findings, [])

    def test_literals_with_comment_syntax(self) -> None:
        result = analyze_fixture("literals_with_comment_syntax", min_tokens=40)
        self.assertEqual(len(result.findings), 1)
        report = MODULE.format_report(result, 10)
        self.assertIn("crates/demo/src/a.rs", report)
        self.assertIn("crates/demo/src/b.rs", report)
        self.assertNotIn("crates/demo/src/c.rs", report)

    def test_generated_files_are_excluded(self) -> None:
        result = analyze_fixture("generated_files")
        self.assertEqual(result.findings, [])

    def test_allow_marker_excludes_intentional_reference(self) -> None:
        result = analyze_fixture("allowed_marker")
        self.assertEqual(result.findings, [])

    def test_report_caps_output(self) -> None:
        result = analyze_fixture("two_new_copies")
        finding = result.findings[0]
        result.findings = [finding, finding]
        report = MODULE.format_report(result, 1)
        self.assertIn("**2 finding(s)** (showing 1, capped at 1)", report)
        self.assertIn("1 additional finding(s) omitted (cap: 1).", report)

    def test_cli_is_warning_only_and_writes_summary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="clone-pilot-cli-") as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            git(repo, "init", "-q")
            base = commit_tree(repo, FIXTURES / "new_copy_of_old_code" / "base", "base")
            head = commit_tree(repo, FIXTURES / "new_copy_of_old_code" / "head", "head")
            summary = root / "summary.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo",
                    str(repo),
                    "--base",
                    base,
                    "--head",
                    head,
                    "--min-tokens",
                    "20",
                    "--summary",
                    str(summary),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("1 finding(s)", proc.stdout)
            self.assertIn("1 finding(s)", summary.read_text())


if __name__ == "__main__":
    unittest.main()
