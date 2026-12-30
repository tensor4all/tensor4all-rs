#!/usr/bin/env python3
"""Tests for scripts/rename-to-tenkai.py: every rule, every exception, and the behaviour of a run."""
import contextlib
import importlib.util
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("rename-to-tenkai.py")
spec = importlib.util.spec_from_file_location("rename_to_tenkai", SCRIPT)
rename = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rename)

MANIFEST = '[package]\nname = "tensor4all-core"\n'
GITHUB = "https://github.com/tensor4all"
NOTE = rename.NOTE


class Repo(unittest.TestCase):
    """A temporary git repository with the given files."""

    def repo(self, files):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write(files)
        return self.root

    def write(self, files):
        for name, content in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content if isinstance(content, bytes) else content.encode())
        rename.git(self.root, "add", "-A")

    def run_script(self, *args):
        """(exit status, stdout, stderr) of a run without cargo."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = rename.main(["--no-tools", "--root", str(self.root), *args])
        return status, out.getvalue(), err.getvalue()

    def tree(self):
        return {
            str(p.relative_to(self.root)): p.read_bytes()
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and ".git" not in p.relative_to(self.root).parts
        }

    def renamed(self, files):
        """The contents of `files` after a run."""
        self.repo(files)
        status, _, err = self.run_script()
        self.assertEqual(status, 0, err)
        return {path: (self.root / path).read_text() for path in files}

    def assert_renamed(self, *pairs, name="README.md"):
        """Each old text, in a file of its own called `name`, becomes the new text."""
        after = self.renamed({f"case{i}/{name}": old for i, (old, _) in enumerate(pairs)})
        for i, (old, new) in enumerate(pairs):
            with self.subTest(old):
                self.assertEqual(after[f"case{i}/{name}"], new)

    def assert_kept(self, *texts, name="README.md"):
        self.assert_renamed(*((text, text) for text in texts), name=name)


class RenamingRules(Repo):
    def test_every_crate_with_hyphen_and_underscore(self):
        self.assert_renamed(*((f"`tensor4all-{c}`", f"`tenkai-{c}`") for c in rename.CRATES))
        snake = [c.replace("-", "_") for c in rename.CRATES]
        self.assert_renamed(*((f"use tensor4all_{c}::X;", f"use tenkai_{c}::X;") for c in snake))

    def test_crate_in_other_surroundings(self):
        self.assert_renamed(
            ("crates/tensor4all-core/src/lib.rs", "crates/tenkai-core/src/lib.rs"),
            ("include/tensor4all_capi.h", "include/tenkai_capi.h"),
            ("CARGO_BIN_EXE_tensor4all-tutorial-code", "CARGO_BIN_EXE_tenkai-tutorial-code"),
            ("Tensor4all-core's contract", "tenkai-core's contract"),
            ("'a\\ntensor4all-core = 1'", "'a\\ntenkai-core = 1'"),
            ("a%2Ftensor4all-core", "a%2Ftenkai-core"),
            ("one\ntensor4all-core\ntensor4all_treetn", "one\ntenkai-core\ntenkai_treetn"),
        )

    def test_crate_that_only_the_branch_has(self):
        self.repo({"crates/tensor4all-new/Cargo.toml": '[package]\nname = "tensor4all-new-one"\n',
                   "a.rs": "use tensor4all_new_one::X;\n"})
        self.assertEqual(self.run_script()[0], 1)  # the folder is not called like the package
        self.repo({"crates/tensor4all-new-one/Cargo.toml": '[package]\nname = "tensor4all-new-one"\n',
                   "a.rs": "use tensor4all_new_one::X;\n"})
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual((self.root / "a.rs").read_text(), "use tenkai_new_one::X;\n")
        self.assertTrue((self.root / "crates/tenkai-new-one/Cargo.toml").is_file())

    def test_repository(self):
        self.assert_renamed(
            ("# tensor4all-rs.", "# tenkai-rs."),
            ("Tensor4all-rs runs", "tenkai-rs runs"),
            ("tensor4all-rs#1994", "tenkai-rs#1994"),
            (f"{GITHUB}/tensor4all-rs/issues/1", f"{GITHUB}/tenkai-rs/issues/1"),
            (f"{GITHUB}/tensor4all-rs.git", f"{GITHUB}/tenkai-rs.git"),
            ("tensor4all/tensor4all-rs#1", "tensor4all/tenkai-rs#1"),
            ("https://tensor4all.org/tensor4all-rs/rustdoc/tensor4all_core/",
             "https://tensor4all.org/tenkai-rs/rustdoc/tenkai_core/"),
            ("tensor4all-rs-specific, ../tensor4all-rs-feature", "tenkai-rs-specific, ../tenkai-rs-feature"),
            ("skills/use-tensor4all-rs/SKILL.md", "skills/use-tenkai-rs/SKILL.md"),
        )

    def test_environment_variables(self):
        self.assert_renamed(
            ('"${TENSOR4ALL_CARGO_PROFILE:-release}"', '"${TENKAI_CARGO_PROFILE:-release}"'),
            ("TENSOR4ALL_DATA_DIR=/tmp/x run", "TENKAI_DATA_DIR=/tmp/x run"),
            ("TENSOR4ALL_*", "TENKAI_*"),
            ("#ifndef TENSOR4ALL_CAPI_H", "#ifndef TENKAI_CAPI_H"),
            ("TENSOR4ALL_FOO_TENSOR4ALL_BAR", "TENKAI_FOO_TENKAI_BAR"),
        )

    def test_name_in_text_is_lowercase(self):
        self.assert_renamed(
            ("for tensor4all.", "for tenkai."),
            ("Tensor4all must not", "tenkai must not"),
            ("tensor4all's pool", "tenkai's pool"),
            ("every tensor4all crate", "every tenkai crate"),
            ("import tensor4all as t4a", "import tenkai as t4a"),
            ("the Rust/tensor4all version", "the Rust/tenkai version"),
        )

    def test_identifiers(self):
        self.assert_renamed(*((f"x tensor4all-{w} y", f"x tenkai-{w} y") for w in rename.IDENTIFIERS))
        self.assert_renamed(
            ('"tensor4all_hdf5_test_{}.h5"', '"tenkai_hdf5_test_{}.h5"'),
            ('format!("tensor4all-api-dump-{suffix}")', 'format!("tenkai-api-dump-{suffix}")'),
            ('"tensor4all-test.cpu.v1"', '"tenkai-test.cpu.v1"'),
        )

    def test_name_prefix(self):
        self.assert_renamed(
            ("`tensor4all-*` and `tensor4all_*`", "`tenkai-*` and `tenkai_*`"),
            ("tensor4all-<name>", "tenkai-<name>"),
            ('f"tensor4all-{name}"', 'f"tenkai-{name}"'),
            ('r"tensor4all-(?:treetn|core)"', 'r"tenkai-(?:treetn|core)"'),
        )


class KeepingRules(Repo):
    def test_organization_links(self):
        self.assert_kept(
            f"{GITHUB}/tenferro-rs",
            f"<{GITHUB}>",
            f'<a href="{GITHUB}">tensor4all</a> project',
            "uses: tensor4all/.github/.github/workflows/x.yml@main",
            'owner: "tensor4all",',
            "from tensor4all/ci/1985-part1",
        )

    def test_domain(self):
        self.assert_kept("https://tensor4all.org/T4APlutoExamples/", "tensor4all.github.io", r"tensor4all\.org")

    def test_organization_repositories(self):
        self.assert_kept(
            "tensor4all-meta#184",
            "../tensor4all-agent-rules/rules/index.md",
            f"{GITHUB}/tensor4all-meta/blob/main/x.md",
            "tensor4all-benchmark case 4",
            "`tensor4all-benchmark-correctness` worktree",
        )

    def test_organization_phrases(self):
        self.assert_kept(
            'authors = ["tensor4all collaboration"]',
            "tensor4all contributors",
            "the tensor4all organization",
            "the tensor4all\n  organization",
            "# every other tensor4all\n# repository",
            "another Tensor4all\nrepository",
            "the shared tensor4all agent rules",
            "the tensor4all stack",
            "Three independent Rust projects exist in tensor4all:",
            "`t4a` is short for tensor4all",
        )

    def test_organization_logo(self):
        self.assert_kept('<img alt="tensor4all" src="logo/tensor4all-wordmark.svg">', "tensor4all-wordmark-dark.svg")

    def test_julia_package(self):
        self.assert_kept(
            f"[Tensor4all.jl]({GITHUB}/Tensor4all.jl)",
            r're.compile(r"julia|Tensor4all\.jl")',
            "using Tensor4all\nusing Tensor4all.TreeTN: x\nimport Tensor4all",
            "Tensor4all.rank(dense)",
            'Pkg.build("Tensor4all")',
            "rules/tensor4all-usage-audit.md",
            'export TENSOR4ALL_RS_PATH="$REPO_ROOT"',
        )

    def test_c_symbols(self):
        self.assert_kept("t4a_index_clone(T4A_NULL_POINTER)", name="src/lib.rs")
        self.assert_renamed(
            ("use tensor4all_capi::{t4a_last_error_message, T4A_SUCCESS};",
             "use tenkai_capi::{t4a_last_error_message, T4A_SUCCESS};"),
        )

    def test_retired_crates(self):
        self.assert_kept(*(f"the removed `tensor4all-{c}` crate" for c in rename.RETIRED_CRATES))
        self.assert_kept("tensor4all_tcicore::X", "crates/tensor4all-partitionedtt/src/lib.rs")
        self.assert_renamed(("ex-tensor4all-tcicore in tensor4all-core", "ex-tensor4all-tcicore in tenkai-core"))

    def test_deleted_file(self):
        self.assert_kept("plan/tensor4all-core-api-cleanup.md")

    def test_a_crlf_note_is_kept(self):
        self.repo({"README.md": f"> {NOTE}\r\n"})
        before = self.tree()
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual(self.tree(), before)

    def test_pinned_commit(self):
        self.assert_renamed(
            # The release has the package under its old name; the key is what `use` sees.
            (f'tensor4all-core = {{ git = "{GITHUB}/tensor4all-rs", package = "tensor4all-core", tag = "v0.3.0" }}',
             f'tenkai-core = {{ git = "{GITHUB}/tenkai-rs", package = "tensor4all-core", tag = "v0.3.0" }}'),
            (f'x = {{ git = "{GITHUB}/tensor4all-rs", rev = "0123abc", package = "tensor4all-core" }}',
             f'x = {{ git = "{GITHUB}/tenkai-rs", rev = "0123abc", package = "tensor4all-core" }}'),
            ('package = "tensor4all-core", tag = "<release-tag>"', 'package = "tenkai-core", tag = "<release-tag>"'),
            (f"{GITHUB}/tensor4all-rs/blob/c3b08cb0/crates/tensor4all-core/x.rs",
             f"{GITHUB}/tenkai-rs/blob/c3b08cb0/crates/tensor4all-core/x.rs"),
            (f"{GITHUB}/tensor4all-rs/blob/main/crates/tensor4all-core/x.rs",
             f"{GITHUB}/tenkai-rs/blob/main/crates/tenkai-core/x.rs"),
        )

    def test_changelog_is_history_whole(self):
        text = (
            "# Changelog of tensor4all-rs\n\n## Unreleased - x\n\ntensor4all-core\n\n"
            "## v0.3.0\n\ntensor4all-core\n\n## [0.2.0]\n\ntensor4all-core\n\n"
            "## Verifying an entry\n\ngit grep x v0.2.0 -- crates/tensor4all-core\n"
        )
        self.repo({"CHANGELOG.md": text})
        status, out, _ = self.run_script("--check")
        self.assertEqual(status, 0)
        self.assertIn("keep    CHANGELOG.md:1: [keep:changelog] tensor4all\n", out)
        self.assertNotIn("change  CHANGELOG.md", out)
        self.assertNotIn("note    CHANGELOG.md", out)
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual((self.root / "CHANGELOG.md").read_text(), text)
        status, out, _ = self.run_script()
        self.assertEqual(status, 0)
        self.assertEqual(out.splitlines()[-1], "0 files change, 0 files move, 0 notes, 0 unexplained old names")

    def test_a_living_changelog_fragment_is_renamed(self):
        # changelog_fragments.py deletes fragments at release, so every file
        # under changelog.d is unreleased and not history.
        after = self.renamed({"changelog.d/123-behavior.md": "- `tensor4all-core` changed.\n"})
        self.assertEqual(after["changelog.d/123-behavior.md"], "- `tenkai-core` changed.\n")


class History(Repo):
    def test_folders_and_dated_files_keep_the_name_and_get_a_note(self):
        text = "# Title\n\n`tensor4all-core` of tensor4all-rs, tensor4all-unknown\n"
        paths = (
            "docs/worklogs/2026-01-01-x.md", "docs/plans/x.md", "docs/superpowers/plans/x.md",
            "docs/experiments/x.md", "benchmarks/results/x.md", "docs/audit-x-2026-11-04.md",
            "docs/test-reports/test-20260813-000446.md", "benchmarks/2026-10-08-x.md", "slides/x.md",
        )
        after = self.renamed({**dict.fromkeys(paths, text), "slides/x.typ": "// tensor4all-rs"})
        for path in paths:
            with self.subTest(path):
                self.assertEqual(after[path], f"> {NOTE}\n\n{text}")
        self.assertEqual(after["slides/x.typ"], f"// {NOTE}\n\n// tensor4all-rs")

    def test_a_living_design_document_is_renamed(self):
        path = "docs/design/859-x.md"
        self.assertEqual(self.renamed({path: "tensor4all-core"}), {path: "tenkai-core"})

    def test_the_note_goes_to_the_nearest_readme(self):
        self.repo({
            "docs/worklogs/README.md": "# Logs\n",
            "docs/worklogs/a.md": "tensor4all-rs\n",
            "docs/experiments/one/README.md": "# One\n",
            "docs/experiments/one/raw/data.json": '"tensor4all-core"\n',
            "docs/experiments/two/data.csv": "tensor4all-core\n",
            "docs/experiments/no-old-name.md": "x\n",
        })
        before = self.tree()
        self.assertEqual(self.run_script()[0], 0)
        noted = {path for path, content in self.tree().items() if content != before[path]}
        self.assertEqual(noted, {"docs/worklogs/README.md", "docs/experiments/one/README.md"})
        self.assertEqual((self.root / "docs/worklogs/README.md").read_text(), f"> {NOTE}\n\n# Logs\n")

    def test_paths_of_history_files_stay_valid(self):
        self.repo({
            "docs/plans/tensor4all-core-cleanup.md": "x\n",
            "a.md": "docs/plans/tensor4all-core-cleanup.md, [x](tensor4all-core-cleanup.md), "
                    f"{GITHUB}/tensor4all-rs/blob/main/docs/plans/tensor4all-core-cleanup.md\n",
        })
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual(
            (self.root / "a.md").read_text(),
            "docs/plans/tensor4all-core-cleanup.md, [x](tensor4all-core-cleanup.md), "
            f"{GITHUB}/tenkai-rs/blob/main/docs/plans/tensor4all-core-cleanup.md\n",
        )
        self.assertTrue((self.root / "docs/plans/tensor4all-core-cleanup.md").is_file())

    def test_this_script_and_its_tests_are_not_changed(self):
        self.repo({name: "tensor4all-rs tensor4all-unknown\n" for name in rename.SELF})
        before = self.tree()
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual(self.tree(), before)

    def test_a_history_filename_is_kept_and_gets_a_note(self):
        path = "docs/plans/tensor4all-core-cleanup.md"
        self.repo({path: "x\n"})
        status, out, _ = self.run_script("--check")
        self.assertEqual(status, 0)
        self.assertIn(f"keep    {path}: [keep:history-folder] 1 old name(s)\n", out)
        self.assertIn(f"note    {path}\n", out)
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual((self.root / path).read_text(), f"> {NOTE}\n\nx\n")

    def test_a_crlf_note_is_not_duplicated(self):
        self.repo({"docs/plans/x.md": f"> {NOTE}\r\n\r\n# Title\r\n"})
        before = self.tree()
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual(self.tree(), before)


class Behaviour(Repo):
    FILES = {
        "crates/tensor4all-core/Cargo.toml": MANIFEST,
        "crates/tensor4all-core/src/lib.rs": "//! tensor4all-core of tensor4all/tensor4all-rs\r\n",
        "crates/tensor4all-capi/include/tensor4all_capi.h": "t4a_x tensor4all_capi\n",
        "CHANGELOG.md": "# Changelog\n\n## v0.3.0\n\ntensor4all-core\n",
        "docs/plans/x.md": "tensor4all-rs\n",
        "image.png": b"\x89PNG\0\xff",
    }

    def test_check_lists_everything_and_changes_nothing(self):
        self.repo(self.FILES)
        before = self.tree()
        status, out, _ = self.run_script("--check")
        self.assertEqual(status, 0)
        self.assertEqual(self.tree(), before)
        for line in (
            "move    crates/tensor4all-capi/include/tensor4all_capi.h -> crates/tenkai-capi/include/tenkai_capi.h",
            "change  crates/tensor4all-core/src/lib.rs:1: [crate] tensor4all-core -> tenkai-core",
            "keep    crates/tensor4all-core/src/lib.rs:1: [keep:org-link] tensor4all/",
            "keep    docs/plans/x.md: [keep:history-folder] 1 old name(s)",
            "note    docs/plans/x.md",
        ):
            self.assertIn(line + "\n", out)

    def test_run_moves_with_git_and_a_second_run_changes_nothing(self):
        self.repo(self.FILES)
        self.assertEqual(self.run_script()[0], 0)
        first = self.tree()
        self.assertEqual(sorted(first), [
            "CHANGELOG.md",
            "crates/tenkai-capi/include/tenkai_capi.h", "crates/tenkai-core/Cargo.toml",
            "crates/tenkai-core/src/lib.rs", "docs/plans/x.md", "image.png",
        ])
        self.assertEqual(first["crates/tenkai-core/src/lib.rs"], b"//! tenkai-core of tensor4all/tenkai-rs\r\n")
        self.assertEqual(sorted(rename.tracked(self.root)), sorted(first))
        status, out, _ = self.run_script()
        self.assertEqual(status, 0)
        self.assertEqual(out.splitlines()[-1], "0 files change, 0 files move, 0 notes, 0 unexplained old names")
        self.assertEqual(self.tree(), first)

    def test_an_unexplained_name_fails_and_nothing_is_changed(self):
        texts = (
            "tensor4all-unknown", "tensor4all_core_x", "mytensor4all", "xtensor4all-core", "tensor4all2",
            "tensor4all-core-extra", "TENSOR4ALL", "TensoR4all", "tensor4all-rs-other", "TENSOR4ALL_DATA_x",
        )
        self.repo({**{f"docs/{i}.md": f"\n{t}\n" for i, t in enumerate(texts)}, "b.md": "tensor4all-core\n"})
        before = self.tree()
        for args in (["--check"], []):
            status, _, err = self.run_script(*args)
            self.assertEqual(status, 1)
            for i, text in enumerate(texts):
                with self.subTest(text):
                    self.assertIn(f"UNEXPLAINED  docs/{i}.md:2: ", err)
            self.assertEqual(self.tree(), before)

    def test_unexplained_path_binary_and_link(self):
        self.repo({"tensor4all-unknown.md": "x\n"})
        self.assertIn("tensor4all-unknown.md: tensor4all-unknown.md", self.run_script("--check")[2])
        self.repo({"x.bin": b"\0tensor4all"})
        self.assertIn("x.bin: (binary content)", self.run_script("--check")[2])
        self.repo({"a.md": "x\n"})
        os.symlink("crates/tensor4all-core", self.root / "link")
        rename.git(self.root, "add", "-A")
        self.assertIn("link: tensor4all-core", self.run_script("--check")[2])
        # A binary file of the history is explained.
        self.repo({"slides/x.pdf": b"\0tensor4all"})
        self.assertEqual(self.run_script("--check")[0], 0)

    def test_ignored_files_move_with_their_folder(self):
        self.repo({".gitignore": "target/\n", "crates/tensor4all-core/Cargo.toml": MANIFEST})
        built = self.root / "crates/tensor4all-core/target/x"
        built.parent.mkdir()
        built.write_text("built")
        self.assertEqual(self.run_script()[0], 0)
        self.assertFalse((self.root / "crates/tensor4all-core").exists())
        self.assertTrue((self.root / "crates/tenkai-core/target/x").is_file())

    def test_a_branch_that_is_partly_renamed(self):
        self.repo({"crates/tenkai-core/Cargo.toml": MANIFEST.replace("tensor4all", "tenkai"),
                   "crates/tensor4all-core/src/new.rs": "use tensor4all_core::X;\n"})
        self.assertEqual(self.run_script()[0], 0)
        self.assertEqual((self.root / "crates/tenkai-core/src/new.rs").read_text(), "use tenkai_core::X;\n")

    def test_two_files_with_one_new_path(self):
        self.repo({"crates/tenkai-core/a.rs": "1\n", "crates/tensor4all-core/a.rs": "2\n"})
        status, _, err = self.run_script()
        self.assertEqual(status, 1)
        self.assertIn("crates/tenkai-core/a.rs: two files would have this path", err)

    def test_an_open_branch_carried_over_with_the_documented_commands(self):
        def git(*args):
            return rename.git(self.root, "-c", "user.name=t", "-c", "user.email=t@example.com", *args)

        def commit(message):
            git("add", "-A")
            git("commit", "-qm", message)

        lib = "crates/{}-core/src/lib.rs"
        body = "".join(f"line {i}\n" for i in range(20))
        self.repo({"crates/tensor4all-core/Cargo.toml": MANIFEST,
                   lib.format("tensor4all"): "use tensor4all_core::A;\nold\n" + body})
        commit("base")
        git("branch", "topic")
        self.assertEqual(self.run_script()[0], 0)
        commit("rename")
        git("tag", "rename")
        self.write({lib.format("tenkai"): "use tenkai_core::A;\nold\n" + body + "later on main\n"})
        commit("later")
        git("branch", "renamed-main")

        git("checkout", "-q", "topic")
        # The changed line stands next to a renamed one.
        self.write({lib.format("tensor4all"): "use tensor4all_core::A;\nnew tensor4all_core::B\n" + body,
                    "crates/tensor4all-core/src/new.rs": "use tensor4all_core::C;\n"})
        commit("topic")
        git("merge", "-q", "--no-edit", "rename^")
        self.assertEqual(self.run_script()[0], 0)
        commit("carry over")
        carried = git("rev-parse", "HEAD")

        # The plain merge conflicts; the script still reads the tree in that state.
        with self.assertRaises(subprocess.CalledProcessError):
            git("merge", "-q", "--no-edit", "rename")
        self.assertEqual(self.run_script("--check")[0], 0)
        git("merge", "--abort")
        self.assertEqual(git("rev-parse", "HEAD"), carried)

        git("merge", "-q", "--no-edit", "-s", "ours", "rename")
        git("merge", "-q", "--no-edit", "renamed-main")
        self.assertEqual((self.root / lib.format("tenkai")).read_text(),
                         "use tenkai_core::A;\nnew tenkai_core::B\n" + body + "later on main\n")
        self.assertEqual(git("diff", "--name-only", "renamed-main").split(),
                         [lib.format("tenkai"), "crates/tenkai-core/src/new.rs"])

    def test_tools_for_the_order_of_names(self):
        self.repo({"Cargo.lock": "", "Cargo.toml": "", "docs/experiments/x/Cargo.lock": "",
                   "crates/tenkai-py/Cargo.lock": "", "crates/tenkai-capi/src/lib.rs": ""})
        commands = []
        original = rename.subprocess.run

        def record(command, **kwargs):
            if command[0] == "git":
                return original(command, **kwargs)
            commands.append(" ".join(command))

        rename.subprocess.run = record
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rename.run_tools(self.root)
        finally:
            rename.subprocess.run = original
        self.assertEqual(commands, [
            "cargo metadata --format-version 1 --manifest-path Cargo.toml",
            "cargo fmt --all --manifest-path Cargo.toml",
            "cargo metadata --format-version 1 --manifest-path crates/tenkai-py/Cargo.toml",
            "cargo fmt --all --manifest-path crates/tenkai-py/Cargo.toml",
            "rustfmt --edition 2024 crates/tenkai-capi/src/lib.rs",
        ])


if __name__ == "__main__":
    unittest.main()
