#!/usr/bin/env python3
"""Rename this repository from tensor4all-rs to tenkai-rs (#2003).

  rename-to-tenkai.py --check     list what would change and every old name that
                                  stays, with its rule; change nothing
  rename-to-tenkai.py             change the tree, then run the formatter and
                                  refresh the lockfiles
  rename-to-tenkai.py --no-tools  change the tree only

Every occurrence of the old name in a tracked file, or in its path, must be
explained by one rule below: a rule either renames it or keeps it. An occurrence
that no rule explains is an error (exit status 1), and then nothing is changed.
The rules are tried in order and the first match wins, so a rule that keeps a
name stands before the rule that would rename it.

To carry an open pull request over the rename (<rename> is its commit on `main`):

  git merge <rename>^             the last commit with the old name
  scripts/rename-to-tenkai.py
  git add -A && git commit -m "rename to tenkai"
  git merge -s ours <rename>      the branch has all of it already
  git merge origin/main

Without `-s ours`, git merges the rename a second time and stops with a conflict
wherever the branch changed a line next to a renamed one.

A second run changes nothing. Standard library only.
"""
import argparse
import os
import re
import subprocess
import sys
from collections import Counter, namedtuple
from pathlib import Path

NEW = "tenkai"
OLD_RE = re.compile(r"tensor4all", re.I)
NOTE = "Note: this project was called tensor4all-rs until January 2027."

# Crates and tools of this repository, from the `name` fields of its manifests.
# A crate that an open branch adds is found by `manifest_names`.
CRATES = (
    "aci", "benchmarks", "capi", "core", "hdf5", "interpolativeqtt", "itensorlike",
    "partitionedtreetn", "py", "quanticstci", "quanticstransform", "simplett",
    "tensorbackend", "tensorci", "treeaci", "treersi", "treetci", "treetn", "tutorial-code",
)
# Crates that were removed before the rename: they never had the new name.
RETIRED_CRATES = ("cpu-platform", "linalg", "partitionedtt", "tcicore")
# Other repositories of the organization ("benchmark-correctness" is a worktree of one).
ORG_REPOSITORIES = ("agent-rules", "benchmark", "benchmark-correctness", "meta")
# Names in code and compound words that are neither a crate nor a repository.
IDENTIFIERS = (
    # thread, engine, temporary-directory and user-agent names
    "api-dump-", "capi-header-", "cpu-pool", "hdf5_test_", "paper-audit", "test",
    # benchmark row labels
    "conj_mps", "conj_sites_mps", "directsum_mps", "inner_mps",
    "inner_mps_sitewise_binary_contract_no_sim", "inner_mps_sitewise_nary_no_sim",
    "inner_mps_sitewise_pair_no_sim", "inner_mps_sitewise_pair_preconj_no_sim",
    "zipup_mpo_prepared",
    # fixture crates of the script and xtask tests
    "a", "alpha", "b", "beta", "demo", "demo2", "ghost",
    # compound words
    "built", "owned", "side", "specific",
)

# History keeps the old name; `add_notes` puts one line at the top of its README or file.
HISTORY_DIRS = (
    "docs/worklogs/", "docs/plans/", "docs/superpowers/", "docs/experiments/",
    "benchmarks/results/", "slides/",
)
DATED_RE = re.compile(r"^(?:docs|benchmarks)/(?:.*/)?[^/]*20\d\d-?[01]\d[^/]*\.md$")
SELF = ("scripts/rename-to-tenkai.py", "scripts/test-rename-to-tenkai.py")

Rule = namedtuple("Rule", "name new pattern")  # new is None: the old name stays
Hit = namedtuple("Hit", "start end old new rule")  # rule is None: unexplained


def names(words):
    """Alternation of `words`, longest first, with `-` and `_` interchangeable."""
    ordered = sorted(words, key=lambda w: (-len(w), w))
    return "(?:" + "|".join(re.sub("[-_]", "[-_]", w) for w in ordered) + ")"


def make_rules(crates):
    end = r"(?![A-Za-z0-9_]|-[A-Za-z0-9])"  # the name ends here

    def rule(name, new, pattern):
        return Rule(name, new, re.compile(pattern))

    return [
        # Kept: the organization and what belongs to it.
        rule("keep:domain", None, r"tensor4all\\?\.(?:org|github\\?\.io)\b"),
        rule("keep:org-link", None,
             r"tensor4all/(?=[\w.{$<*-])|(?<=github\.com/)tensor4all(?![\w/.-])"
             r"|(?<=github\.com/tensor4all\">)tensor4all(?=</a>)|(?<=owner: [\"'])tensor4all(?=[\"'])"),
        rule("keep:org-repository", None, rf"tensor4all-{names(ORG_REPOSITORIES)}{end}"),
        rule("keep:org-phrase", None,
             r"[Tt]ensor4all(?=\s+(?:(?:#|//[/!]?|\*|>)\s*)?"
             r"(?:collaboration|contributors|organi[sz]ation|stack|agent rules|repositor(?:y|ies))\b)"
             r"|(?<=projects exist in )tensor4all(?=:)|(?<=short for )tensor4all\b"),
        rule("keep:org-logo", None, r"tensor4all-wordmark(?:-dark)?\.svg|(?<=<img alt=\")tensor4all(?=\")"),
        # Kept: Tensor4all.jl, its modules, its rule file and the variable its build script reads.
        rule("keep:julia-package", None,
             r"Tensor4all\\?\.(?=[A-Za-z])|(?<=using )Tensor4all\b|(?<=import )Tensor4all\b"
             r"|(?<=\(\")Tensor4all(?=\"\))|tensor4all-usage-audit\.md|TENSOR4ALL_RS_PATH\b"),
        # Kept: names that only exist before the rename.
        rule("keep:retired-crate", None, rf"tensor4all[-_]{names(RETIRED_CRATES)}{end}"),
        rule("keep:deleted-file", None, r"(?<=plan/)tensor4all-core-api-cleanup\.md"),
        # Renamed.
        rule("env", "TENKAI", r"TENSOR4ALL_(?:[A-Z0-9_]*[A-Z0-9])?(?![A-Za-z0-9_])"),
        rule("repository", NEW, rf"[Tt]ensor4all-rs(?:-(?:specific|feature))?{end}"),
        rule("crate", NEW, rf"[Tt]ensor4all[-_]{names(crates)}{end}"),
        rule("identifier", NEW, rf"tensor4all[-_]{names(IDENTIFIERS)}(?:(?<=[-_])|{end})"),
        # `tensor4all-*`, `tensor4all_<name>`, `tensor4all-{name}`, `tensor4all-(?:core|...)`
        rule("name-prefix", NEW, r"tensor4all[-_](?![A-Za-z0-9_-])"),
        rule("bare-name", NEW, r"[Tt]ensor4all(?![A-Za-z0-9_-])"),
    ]


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def tracked(root):
    # During a merge, git lists a file with a conflict once per side.
    return list(dict.fromkeys(p for p in git(root, "ls-files", "-z").split("\0") if p))


def read_text(path):
    """The text of a file, or None if it is not UTF-8 text."""
    data = path.read_bytes()
    try:
        return None if b"\0" in data else data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def history_rule(path):
    if path in SELF:
        return "keep:this-script"
    if path.startswith(HISTORY_DIRS):
        return "keep:history-folder"
    if DATED_RE.match(path):
        return "keep:dated-file"
    return None


def manifest_names(root, files):
    """Suffixes of the package and target names that the living manifests declare."""
    found = set()
    for path in files:
        if path.rsplit("/", 1)[-1] == "Cargo.toml" and not history_rule(path):
            text = read_text(root / path) or ""
            found.update(re.findall(r'^name\s*=\s*"(?:tensor4all|tenkai)[-_]([\w-]+)"', text, re.M))
    return found - set(RETIRED_CRATES) - set(ORG_REPOSITORIES)


class Renamer:
    def __init__(self, root):
        self.root = Path(root)
        self.files = [f for f in tracked(self.root) if os.path.lexists(self.root / f)]
        self.rules = make_rules(set(CRATES) | manifest_names(self.root, self.files))
        self.history_names = {
            Path(f).name for f in self.files if history_rule(f) and OLD_RE.search(Path(f).name)
        }

    def context_rule(self, text, start):
        """Rules that need the text around the name."""
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", start)
        line = text[line_start:line_end if line_end >= 0 else len(text)]
        at = start - line_start
        if line.rstrip("\r").endswith(NOTE):
            return "keep:note"
        # A path inside a history folder, or the name of a history file.
        before = re.search(r"[\w./-]*\Z", line[:at]).group()
        token = before + re.match(r"[\w./-]*", line[at:]).group()
        if any(d in before for d in HISTORY_DIRS):
            return "keep:history-path"
        name = token.rsplit("/", 1)[-1].rstrip(".")
        if name in self.history_names and "/" not in token[len(before):]:
            return "keep:history-path"
        # The tree of an old commit, or a package taken from an old release, has the old names.
        if re.search(r"/(?:blob|tree|raw)/[0-9a-f]{7,40}/[\w./-]*\Z", line[:at]):
            return "keep:pinned-commit"
        if re.search(r'package\s*=\s*"\Z', line[:at]) and re.search(
            r'(?:\btag\s*=\s*"v?\d|\brev\s*=\s*"[0-9a-f]{7,40}")', line
        ):
            return "keep:pinned-commit"
        return None

    def hits(self, text):
        out, pos = [], 0
        while m := OLD_RE.search(text, pos):
            start = m.start()
            hit = None
            if name := self.context_rule(text, start):
                hit = Hit(start, m.end(), m.group(), None, name)
            # A letter or digit before the name makes it another word, except in `\n` and `%2F`.
            elif re.search(r"(?:\A|[^A-Za-z0-9]|\\[A-Za-z]|%2[Ff])\Z", text[max(0, start - 3):start]):
                for rule in self.rules:
                    if r := rule.pattern.match(text, start):
                        old = r.group()
                        new = None if rule.new is None else rule.new + old[len("tensor4all"):]
                        hit = Hit(start, r.end(), old, new, rule.name)
                        break
            if hit is None:
                word = re.match(r"[\w.-]*", text[start:]).group()
                hit = Hit(start, m.end(), word, None, None)
            out.append(hit)
            pos = m.end()
        return out

    def text_hits(self, path, text):
        # CHANGELOG.md is history whole: old entries keep the names of their release.
        if path.rsplit("/", 1)[-1] == "CHANGELOG.md":
            return [Hit(m.start(), m.end(), m.group(), None, "keep:changelog") for m in OLD_RE.finditer(text)]
        if whole := history_rule(path):
            return [Hit(m.start(), m.end(), m.group(), None, whole) for m in OLD_RE.finditer(text)]
        return self.hits(text)

    def new_path(self, path):
        """(new path, hits) for a path; each component is a name of its own."""
        if whole := history_rule(path):
            hits = [Hit(m.start(), m.end(), m.group(), None, whole) for m in OLD_RE.finditer(path)]
            return path, hits
        parts, hits = [], []
        for part in path.split("/"):
            found = self.hits(part)
            hits += found
            parts.append(substitute(part, found))
        return "/".join(parts), hits

    def scan(self):
        plan = Plan()
        for path in self.files:
            full = self.root / path
            new, hits = self.new_path(path)
            plan.record(path, None, hits)
            if new != path:
                plan.moves[path] = new
            if full.is_symlink():
                plan.record(path, None, self.hits(os.readlink(full)), symlink=True)
                continue
            if not full.is_file():  # a submodule
                continue
            text = read_text(full)
            if text is None:
                if OLD_RE.search(full.read_bytes().decode("latin-1")):
                    plan.record(path, None, [Hit(0, 0, "(binary content)", None, history_rule(path))])
                continue
            hits = self.text_hits(path, text)
            plan.record(path, text, hits)
            changed = substitute(text, hits)
            if changed != text:
                plan.contents[path] = changed
        self.add_notes(plan)
        for target, count in Counter(plan.moves.get(f, f) for f in self.files).items():
            if count > 1:
                plan.unexplained.append(f"{target}: two files would have this path")
        return plan

    def add_notes(self, plan):
        """One line at the top of the README of each history folder, or of the file."""
        files = set(self.files)
        targets = set()
        for path in plan.history:
            if path in SELF:
                continue
            target = path
            root = next((d for d in HISTORY_DIRS if path.startswith(d)), None)
            folder = os.path.dirname(path)
            while root and (folder + "/").startswith(root):
                if f"{folder}/README.md" in files:
                    target = f"{folder}/README.md"
                    break
                folder = os.path.dirname(folder)
            targets.add(target)
        for path in sorted(targets):
            prefix = {".md": "> ", ".typ": "// "}.get(Path(path).suffix)
            if prefix is None:  # data: a line at the top would damage it
                continue
            text = plan.contents.get(path) or read_text(self.root / path)
            line = prefix + NOTE
            if text.split("\n", 1)[0].rstrip("\r") != line:
                plan.notes.append(path)
                plan.contents[path] = f"{line}\n\n{text}"

    def apply(self, plan):
        for path, text in plan.contents.items():
            (self.root / path).write_bytes(text.encode("utf-8"))
        # Move folders as a whole (this takes ignored files along), deepest first.
        steps = set()
        for old, new in plan.moves.items():
            a, b = old.split("/"), new.split("/")
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    steps.add(("/".join(a[: i + 1]), "/".join([*a[:i], y])))
        for old, new in sorted(steps, key=lambda s: (-s[0].count("/"), s)):
            if not os.path.lexists(self.root / new):
                git(self.root, "mv", old, new)
                continue
            # The new folder exists already (a branch that is partly renamed): file by file.
            for f in git(self.root, "ls-files", "-z", "--", old).split("\0"):
                if f:
                    target = new + f[len(old):]
                    (self.root / target).parent.mkdir(parents=True, exist_ok=True)
                    git(self.root, "mv", f, target)


class Plan:
    def __init__(self):
        self.contents, self.moves = {}, {}
        self.notes, self.changes, self.kept, self.unexplained = [], [], [], []
        self.history = set()
        self.counts = Counter()

    def record(self, path, text, hits, symlink=False):
        history = Counter()
        for h in hits:
            where = path if text is None else f"{path}:{text.count(chr(10), 0, h.start) + 1}"
            if h.rule is None or (symlink and h.new):
                self.unexplained.append(f"{where}: {h.old}")
                continue
            self.counts[h.rule] += 1
            if h.new is not None:
                self.changes.append(f"{where}: [{h.rule}] {h.old} -> {h.new}")
            elif h.rule in ("keep:history-folder", "keep:dated-file", "keep:this-script"):
                history[h.rule] += 1
            else:
                self.kept.append(f"{where}: [{h.rule}] {h.old}")
        for rule, count in history.items():
            self.history.add(path)
            self.kept.append(f"{path}: [{rule}] {count} old name(s)")

    def report(self, out):
        for old, new in self.moves.items():
            print(f"move    {old} -> {new}", file=out)
        for line in self.changes:
            print(f"change  {line}", file=out)
        for path in self.notes:
            print(f"note    {path}", file=out)
        for line in self.kept:
            print(f"keep    {line}", file=out)

    def summary(self, out):
        for rule, count in sorted(self.counts.items()):
            print(f"{count:7d}  {rule}", file=out)
        print(
            f"{len(self.contents)} files change, {len(self.moves)} files move, {len(self.notes)} notes, "
            f"{len(self.unexplained)} unexplained old names",
            file=out,
        )


def substitute(text, hits):
    out, pos = [], 0
    for h in hits:
        if h.new is not None:
            # Replace only the old-name prefix: a rule may match across a second
            # occurrence (TENSOR4ALL_A_TENSOR4ALL_B), and that one has its own hit.
            prefix = h.new[:len(h.new) - (len(h.old) - len("tensor4all"))]
            out += [text[pos:h.start], prefix]
            pos = h.start + len("tensor4all")
    return "".join(out) + text[pos:]


def run_tools(root):
    """Redo what depends on the order and the length of names."""
    commands = []
    for path in tracked(root):
        if path.rsplit("/", 1)[-1] == "Cargo.lock" and not history_rule(path):
            manifest = str(Path(path).with_name("Cargo.toml"))
            commands.append(["cargo", "metadata", "--format-version", "1", "--manifest-path", manifest])
            commands.append(["cargo", "fmt", "--all", "--manifest-path", manifest])
    # The paused C API is outside every workspace, so `cargo fmt` cannot load its manifest.
    capi = f"crates/{NEW}-capi/src/lib.rs"
    if (root / capi).is_file():
        commands.append(["rustfmt", "--edition", "2024", capi])
    for command in commands:
        print("run    ", " ".join(command))
        subprocess.run(command, cwd=root, check=True, stdout=subprocess.DEVNULL)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="list the changes and the kept names; change nothing")
    ap.add_argument("--no-tools", action="store_true", help="do not run cargo and rustfmt after the change")
    ap.add_argument("--root", default=".", help="a directory of the checkout (default: the current one)")
    args = ap.parse_args(argv)
    root = Path(git(args.root, "rev-parse", "--show-toplevel").rstrip("\n"))
    renamer = Renamer(root)
    plan = renamer.scan()
    if args.check:
        plan.report(sys.stdout)
    plan.summary(sys.stdout)
    if plan.unexplained:
        for line in plan.unexplained:
            print(f"UNEXPLAINED  {line}", file=sys.stderr)
        print(f"No rule of {SELF[0]} explains the names above. Add one; nothing was changed.", file=sys.stderr)
        return 1
    if args.check or not (plan.contents or plan.moves):
        return 0
    renamer.apply(plan)
    if not args.no_tools:
        run_tools(root)
    print("Done. Review the change, then `git add -A` and commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
