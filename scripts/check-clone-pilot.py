#!/usr/bin/env python3
"""Warning-only pilot: report newly added duplicated Rust token blocks (#1992).

The check compares the merge base with the pull request head.  Rust source is
lexed into tokens with comments and formatting removed; string/byte/raw string
literals stay single tokens, so comment syntax inside a literal is never read
as a comment.  A repeated token block is reported only when the head tree has
more copies of it than the merge base, which keeps unchanged clones, simple
moves, comment edits and formatting-only edits out of the report.

The job is advisory.  It always exits 0 after a successful scan (a usage or
internal error still fails), writes its findings to stdout and, with
``--summary``, to the GitHub step summary.  It runs no PR code, uploads
nothing, needs no external service and uses read-only repository access.

Exclusions (kept out of both the base and head token trees):
  * ``scripts/fixtures/clone-pilot/`` -- the detector's own fixtures;
  * conventional generated locations: a ``generated`` directory segment,
    ``generated.rs``, ``generated_*.rs``, ``*_generated.rs`` and
    ``*.generated.rs``;
  * a file whose first 20 lines contain ``@generated`` or ``DO NOT EDIT``;
  * a file whose first 20 lines contain ``clone-pilot: allow`` (the explicit
    escape hatch for an intentional independent reference or test fixture).
    Document the reason in the pull request; the warning is advisory.

Tests and production code stay distinguishable: paths under ``tests`` or
``benches``, and test.rs/tests.rs/test_*.rs/*_test.rs/*_tests.rs filenames are
labelled ``test``; everything else is ``production``.  Inline ``#[cfg(test)]``
modules inside a production file keep the file's ``production`` label.

Overlapping matches are collapsed: findings are grouped by exact token
sequence and, longest first, occurrences that overlap an already kept finding
are dropped.
"""

from __future__ import annotations

import argparse
import bisect
import difflib
import re
import subprocess
import sys
import time
from array import array
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MIN_TOKENS = 50
DEFAULT_MAX_FINDINGS = 10
FIXTURE_PREFIX = "scripts/fixtures/clone-pilot/"
GENERATED_DIRS = {"generated"}
GENERATED_MARKER_RE = re.compile(r"@generated|do not edit", re.IGNORECASE)
ALLOW_MARKER_RE = re.compile(r"clone-pilot\s*:\s*allow", re.IGNORECASE)

MASK = (1 << 64) - 1
HASH_BASE = 1_000_003

WS_RE = re.compile(r"\s+")
RAW_START_RE = re.compile(r'(?:b|c)?r(#*)"')
STRING_RE = re.compile(r'(?:b|c)?"(?:\\.|[^"\\])*"', re.DOTALL)
CHAR_RE = re.compile(
    r"(?:b)?'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\])'",
    re.DOTALL,
)
LIFETIME_RE = re.compile(r"'(?:r#)?[^\W\d]\w*", re.UNICODE)
IDENT_RE = re.compile(r"(?:r#)?[^\W\d]\w*", re.UNICODE)
NUMBER_RE = re.compile(
    r"0[xX][0-9a-fA-F_]+(?:[A-Za-z_][A-Za-z0-9_]*)?"
    r"|0[bB][01_]+(?:[A-Za-z_][A-Za-z0-9_]*)?"
    r"|0[oO][0-7_]+(?:[A-Za-z_][A-Za-z0-9_]*)?"
    r"|[0-9][0-9_]*(?:\.[0-9][0-9_]*)?(?:[eE][+-]?[0-9_]+)?"
    r"(?:[A-Za-z_][A-Za-z0-9_]*)?"
)


class TokenInterner:
    def __init__(self) -> None:
        self._ids: dict[str, int] = {}

    def intern(self, text: str) -> int:
        token_id = self._ids.get(text)
        if token_id is None:
            token_id = len(self._ids)
            self._ids[text] = token_id
        return token_id


def tokenize(source: str, interner: TokenInterner):
    """Return (token ids, start lines, end lines) with comments and whitespace dropped."""
    ids = array("I")
    start_lines = array("I")
    end_lines = array("I")
    n = len(source)
    i = 0
    line = 1

    def emit(text: str, token_start: int, token_end: int, start_line: int) -> None:
        ids.append(interner.intern(text))
        start_lines.append(start_line)
        end_line = start_line + text.count("\n")
        end_lines.append(end_line)

    while i < n:
        ws = WS_RE.match(source, i)
        if ws is not None:
            line += ws.group(0).count("\n")
            i = ws.end()
            continue
        if source.startswith("//", i):
            newline = source.find("\n", i)
            i = n if newline == -1 else newline
            continue
        if source.startswith("/*", i):
            depth = 1
            j = i + 2
            while depth and j < n:
                open_at = source.find("/*", j)
                close_at = source.find("*/", j)
                if close_at == -1:
                    j = n
                    break
                if open_at != -1 and open_at < close_at:
                    depth += 1
                    j = open_at + 2
                else:
                    depth -= 1
                    j = close_at + 2
            line += source.count("\n", i, j)
            i = j
            continue

        raw_start = RAW_START_RE.match(source, i)
        if raw_start is not None:
            hashes = raw_start.group(1)
            close = source.find('"' + hashes, raw_start.end())
            if close != -1:
                end = close + 1 + len(hashes)
                start_line = line
                emit(source[i:end], i, end, start_line)
                line = end_lines[-1]
                i = end
                continue

        string = STRING_RE.match(source, i)
        if string is not None:
            text = string.group(0)
            emit(text, i, string.end(), line)
            line = end_lines[-1]
            i = string.end()
            continue

        char = CHAR_RE.match(source, i)
        if char is not None:
            text = char.group(0)
            emit(text, i, char.end(), line)
            line = end_lines[-1]
            i = char.end()
            continue

        lifetime = LIFETIME_RE.match(source, i)
        if lifetime is not None:
            text = lifetime.group(0)
            emit(text, i, lifetime.end(), line)
            line = end_lines[-1]
            i = lifetime.end()
            continue

        ident = IDENT_RE.match(source, i)
        if ident is not None:
            text = ident.group(0)
            emit(text, i, ident.end(), line)
            line = end_lines[-1]
            i = ident.end()
            continue

        number = NUMBER_RE.match(source, i)
        if number is not None:
            text = number.group(0)
            emit(text, i, number.end(), line)
            line = end_lines[-1]
            i = number.end()
            continue

        emit(source[i], i, i + 1, line)
        i += 1

    return ids, start_lines, end_lines


def is_excluded_path(path: str) -> bool:
    if path.startswith(FIXTURE_PREFIX):
        return True
    parts = path.split("/")
    if any(part in GENERATED_DIRS for part in parts[:-1]):
        return True
    name = parts[-1]
    return (
        name == "generated.rs"
        or name.startswith("generated_")
        or name.endswith("_generated.rs")
        or name.endswith(".generated.rs")
    )


def is_excluded_source(source: str) -> bool:
    head = "\n".join(source.splitlines()[:20])
    return bool(GENERATED_MARKER_RE.search(head) or ALLOW_MARKER_RE.search(head))


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    if any(part in {"tests", "benches"} for part in parts[:-1]):
        return True
    name = parts[-1]
    return (
        name in {"test.rs", "tests.rs"}
        or name.startswith("test_")
        or name.endswith("_test.rs")
        or name.endswith("_tests.rs")
    )


@dataclass
class FileSpan:
    path: str
    blob: str
    start: int
    end: int
    test: bool
    changed: bool = False


@dataclass
class TreeIndex:
    ref: str
    tokens: array
    start_lines: array
    end_lines: array
    files: list[FileSpan]
    starts: list[int]

    def file_index(self, pos: int) -> int:
        return bisect.bisect_right(self.starts, pos) - 1

    def location(self, pos: int, length: int) -> str:
        fi = self.file_index(pos)
        span = self.files[fi]
        start_line = self.start_lines[pos]
        end_line = self.end_lines[pos + length - 1]
        where = f"{span.path}:{start_line}"
        if end_line != start_line:
            where += f"-{end_line}"
        return f"`{where}` ({'test' if span.test else 'production'})"


class GitError(RuntimeError):
    pass


def run_git(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        message = proc.stderr.decode("utf-8", "replace").strip()
        raise GitError(f"git {' '.join(args)} failed: {message}")
    return proc.stdout


def list_rust_blobs(repo: Path, ref: str) -> dict[str, str]:
    raw = run_git(repo, "ls-tree", "-r", "-z", ref)
    entries: dict[str, str] = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        meta, _, path_bytes = record.partition(b"\t")
        fields = meta.split()
        if len(fields) != 3 or fields[1] != b"blob":
            continue
        path = path_bytes.decode("utf-8", "surrogateescape")
        if not path.endswith(".rs") or is_excluded_path(path):
            continue
        entries[path] = fields[2].decode("ascii")
    return entries


class BlobReader:
    def __init__(self, repo: Path) -> None:
        self._proc = subprocess.Popen(
            ["git", "-C", str(repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def read(self, sha: str) -> bytes:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(sha.encode("ascii") + b"\n")
        self._proc.stdin.flush()
        header = self._proc.stdout.readline().decode("ascii", "replace").split()
        if len(header) < 3 or header[1] != "blob":
            raise GitError(f"cannot read blob {sha}: {' '.join(header)}")
        size = int(header[2])
        data = self._proc.stdout.read(size)
        self._proc.stdout.read(1)
        return data

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        self._proc.wait()


def build_tree(
    ref: str,
    entries: dict[str, str],
    blobs: BlobReader,
    interner: TokenInterner,
    token_cache: dict[str, tuple[array, array, array] | None],
    changed_paths: set[str] | None = None,
) -> TreeIndex:
    tokens = array("I")
    start_lines = array("I")
    end_lines = array("I")
    files: list[FileSpan] = []
    starts: list[int] = []
    for path in sorted(entries):
        sha = entries[path]
        if sha not in token_cache:
            source = blobs.read(sha).decode("utf-8", "replace")
            token_cache[sha] = None if is_excluded_source(source) else tokenize(source, interner)
        cached = token_cache[sha]
        if cached is None:
            continue
        file_tokens, file_start_lines, file_end_lines = cached
        start = len(tokens)
        tokens.extend(file_tokens)
        start_lines.extend(file_start_lines)
        end_lines.extend(file_end_lines)
        starts.append(start)
        files.append(
            FileSpan(
                path=path,
                blob=sha,
                start=start,
                end=len(tokens),
                test=is_test_path(path),
                changed=changed_paths is not None and path in changed_paths,
            )
        )
    return TreeIndex(ref, tokens, start_lines, end_lines, files, starts)


def window_hashes(tokens: array, start: int, end: int, k: int):
    h = 0
    for idx in range(start, start + k):
        h = (h * HASH_BASE + tokens[idx]) & MASK
    yield start, h
    power = pow(HASH_BASE, k - 1, 1 << 64)
    for pos in range(start + 1, end - k + 1):
        h = (((h - tokens[pos - 1] * power) & MASK) * HASH_BASE + tokens[pos + k - 1]) & MASK
        yield pos, h


def collect_candidate_hashes(tree: TreeIndex, k: int) -> set[int]:
    candidates: set[int] = set()
    for span in tree.files:
        if not span.changed or span.end - span.start < k:
            continue
        for _, h in window_hashes(tree.tokens, span.start, span.end, k):
            candidates.add(h)
    return candidates


def collect_positions(
    tree: TreeIndex, k: int, wanted: set[int]
) -> dict[int, list[int]]:
    positions: dict[int, list[int]] = {}
    for span in tree.files:
        if span.end - span.start < k:
            continue
        for pos, h in window_hashes(tree.tokens, span.start, span.end, k):
            if h in wanted:
                bucket = positions.get(h)
                if bucket is None:
                    positions[h] = [pos]
                else:
                    bucket.append(pos)
    return positions


def hash_window(tokens: array, pos: int, k: int) -> int:
    h = 0
    for idx in range(pos, pos + k):
        h = (h * HASH_BASE + tokens[idx]) & MASK
    return h


def extend_pair(
    tokens: array, starts: list[int], files: list[FileSpan], p: int, q: int, k: int
) -> tuple[int, int, int]:
    fp = files[bisect.bisect_right(starts, p) - 1]
    fq = files[bisect.bisect_right(starts, q) - 1]
    same_file = fp is fq
    max_left = min(p - fp.start, q - fq.start)
    max_right = min(fp.end - p, fq.end - q)
    left = 0
    while (
        left < max_left
        and tokens[p - left - 1] == tokens[q - left - 1]
        and (not same_file or p + k < q - left)
    ):
        left += 1
    right = k
    while (
        right < max_right
        and tokens[p + right] == tokens[q + right]
        and (not same_file or p + right < q - left)
    ):
        right += 1
    return p - left, q - left, left + right


def find_matches(tree: TreeIndex, k: int) -> set[tuple[int, int, int]]:
    candidates = collect_candidate_hashes(tree, k)
    if not candidates:
        return set()
    positions_by_hash = collect_positions(tree, k, candidates)
    matches: set[tuple[int, int, int]] = set()
    for positions in positions_by_hash.values():
        if len(positions) < 2:
            continue
        for idx, p in enumerate(positions):
            span = tree.files[tree.file_index(p)]
            if not span.changed:
                continue
            prev_idx = bisect.bisect_right(positions, p - k) - 1
            next_idx = bisect.bisect_left(positions, p + k)
            for q in (
                positions[prev_idx] if prev_idx >= 0 else None,
                positions[next_idx] if next_idx < len(positions) else None,
            ):
                if q is None:
                    continue
                a, b, length = extend_pair(
                    tree.tokens, tree.starts, tree.files, min(p, q), max(p, q), k
                )
                matches.add((a, b, length))
    return matches


def compute_added_ranges(
    head: TreeIndex,
    base_entries: dict[str, str],
    token_cache: dict[str, tuple[array, array, array] | None],
) -> dict[int, list[tuple[int, int]]]:
    """Return head token ranges inserted or changed relative to the same path at base."""
    added: dict[int, list[tuple[int, int]]] = {}
    for fi, span in enumerate(head.files):
        base_sha = base_entries.get(span.path)
        if base_sha == span.blob:
            continue
        if base_sha is None:
            added[fi] = [(span.start, span.end)]
            continue
        head_cached = token_cache.get(span.blob)
        base_cached = token_cache.get(base_sha)
        head_ids = head_cached[0] if head_cached is not None else array("I")
        base_ids = base_cached[0] if base_cached is not None else array("I")
        matcher = difflib.SequenceMatcher(None, base_ids, head_ids, autojunk=False)
        ranges: list[tuple[int, int]] = []
        cursor = 0
        for _a, b, size in matcher.get_matching_blocks():
            if b > cursor:
                ranges.append((span.start + cursor, span.start + b))
            cursor = max(cursor, b + size)
        if cursor < len(head_ids):
            ranges.append((span.start + cursor, span.end))
        if ranges:
            added[fi] = ranges
    return added


def has_significant_added_run(
    tree: TreeIndex,
    locs: list[int],
    length: int,
    added_ranges: dict[int, list[tuple[int, int]]],
    min_tokens: int,
) -> bool:
    """Require a newly inserted/changed run of at least min_tokens in one copy.

    This keeps an unchanged clone from being reported just because both copies
    gained the same short token suffix (for example two new function headers
    appended to files that already shared a block).
    """
    for pos in locs:
        fi = tree.file_index(pos)
        end = pos + length
        for range_start, range_end in added_ranges.get(fi, ()):
            if range_end <= pos:
                continue
            if range_start >= end:
                break
            if min(range_end, end) - max(range_start, pos) >= min_tokens:
                return True
    return False


def exact_occurrences(
    tree: TreeIndex, positions: list[int], seq_bytes: bytes, length: int
) -> list[int]:
    found: list[int] = []
    for pos in positions:
        fi = tree.file_index(pos)
        if pos + length > tree.files[fi].end:
            continue
        if tree.tokens[pos : pos + length].tobytes() == seq_bytes:
            found.append(pos)
    return found


@dataclass
class Finding:
    length: int
    seq_bytes: bytes
    head_locs: list[int]
    base_count: int
    head_count: int


def collapse_findings(
    tree: TreeIndex,
    findings: list[Finding],
    added_ranges: dict[int, list[tuple[int, int]]],
    min_tokens: int,
) -> list[Finding]:
    findings.sort(key=lambda f: (-f.length, f.head_locs[0]))
    kept: list[Finding] = []
    kept_intervals: dict[int, list[tuple[int, int]]] = {}
    for finding in findings:
        remaining: list[int] = []
        for pos in finding.head_locs:
            fi = tree.file_index(pos)
            end = pos + finding.length
            intervals = kept_intervals.get(fi, [])
            if any(pos < used_end and used_start < end for used_start, used_end in intervals):
                continue
            remaining.append(pos)
        if len(remaining) < 2:
            continue
        if not has_significant_added_run(
            tree, remaining, finding.length, added_ranges, min_tokens
        ):
            continue
        for pos in remaining:
            fi = tree.file_index(pos)
            kept_intervals.setdefault(fi, []).append((pos, pos + finding.length))
        kept.append(
            Finding(
                length=finding.length,
                seq_bytes=finding.seq_bytes,
                head_locs=remaining,
                base_count=finding.base_count,
                head_count=len(remaining),
            )
        )
    return kept


def non_overlapping(locs: list[int], length: int) -> list[int]:
    out: list[int] = []
    last_end = -1
    for pos in locs:
        if pos < last_end:
            continue
        out.append(pos)
        last_end = pos + length
    return out


@dataclass
class Result:
    base_ref: str
    head_ref: str
    min_tokens: int
    elapsed: float
    head_files: int
    head_tokens: int
    base_files: int
    base_tokens: int
    findings: list[Finding]
    tree: TreeIndex


def analyze(
    repo: Path,
    base_ref: str,
    head_ref: str,
    min_tokens: int,
    changed_paths: set[str] | None = None,
) -> Result:
    started = time.perf_counter()
    head_entries = list_rust_blobs(repo, head_ref)
    base_entries = list_rust_blobs(repo, base_ref)
    if changed_paths is None:
        changed_paths = {
            path
            for path, sha in head_entries.items()
            if base_entries.get(path) != sha
        }
    interner = TokenInterner()
    token_cache: dict[str, tuple[array, array, array] | None] = {}
    blobs = BlobReader(repo)
    try:
        head = build_tree(head_ref, head_entries, blobs, interner, token_cache, changed_paths)
        base = build_tree(base_ref, base_entries, blobs, interner, token_cache)
    finally:
        blobs.close()

    added_ranges = compute_added_ranges(head, base_entries, token_cache)
    matches = find_matches(head, min_tokens)
    sequences: dict[bytes, tuple[int, int]] = {}
    for p, _q, length in matches:
        seq_bytes = head.tokens[p : p + length].tobytes()
        if seq_bytes not in sequences:
            sequences[seq_bytes] = (length, p)

    findings: list[Finding] = []
    if sequences:
        needed = {
            hash_window(head.tokens, rep_pos, min_tokens)
            for _length, rep_pos in sequences.values()
        }
        head_positions = collect_positions(head, min_tokens, needed)
        base_positions = collect_positions(base, min_tokens, needed)
        for seq_bytes, (length, rep_pos) in sequences.items():
            h = hash_window(head.tokens, rep_pos, min_tokens)
            head_locs = non_overlapping(
                exact_occurrences(head, head_positions.get(h, []), seq_bytes, length),
                length,
            )
            base_locs = non_overlapping(
                exact_occurrences(base, base_positions.get(h, []), seq_bytes, length),
                length,
            )
            if len(head_locs) <= len(base_locs):
                continue
            if len(head_locs) < 2:
                continue
            if not has_significant_added_run(
                head, head_locs, length, added_ranges, min_tokens
            ):
                continue
            findings.append(
                Finding(
                    length=length,
                    seq_bytes=seq_bytes,
                    head_locs=head_locs,
                    base_count=len(base_locs),
                    head_count=len(head_locs),
                )
            )
    findings = collapse_findings(head, findings, added_ranges, min_tokens)
    elapsed = time.perf_counter() - started
    return Result(
        base_ref=base_ref,
        head_ref=head_ref,
        min_tokens=min_tokens,
        elapsed=elapsed,
        head_files=len(head.files),
        head_tokens=len(head.tokens),
        base_files=len(base.files),
        base_tokens=len(base.tokens),
        findings=findings,
        tree=head,
    )


def reason_for(finding: Finding) -> str:
    if finding.base_count == 0:
        return "new duplicate block: no copy existed at the merge base"
    return (
        "new copy of a block already at the merge base "
        f"({finding.base_count} there, {finding.head_count} now)"
    )


def format_report(result: Result, max_findings: int) -> str:
    lines = [
        "## Clone pilot: newly duplicated Rust blocks (advisory)",
        "",
        f"Compared merge base `{result.base_ref}` with head `{result.head_ref}`.",
        (
            f"Minimum match: {result.min_tokens} tokens. "
            f"Scanned {result.head_files} head files / {result.head_tokens} tokens "
            f"and {result.base_files} base files / {result.base_tokens} tokens "
            f"in {result.elapsed:.2f}s."
        ),
        "",
    ]
    total = len(result.findings)
    if total == 0:
        lines.append("No newly introduced repeated Rust blocks found.")
    else:
        shown = result.findings[:max_findings]
        lines.append(
            f"**{total} finding(s)**"
            + (f" (showing {len(shown)}, capped at {max_findings})" if total > len(shown) else "")
        )
        for index, finding in enumerate(shown, 1):
            lines.append("")
            lines.append(
                f"### {index}. {finding.length} tokens - {reason_for(finding)}"
            )
            for pos in finding.head_locs:
                lines.append(f"- {result.tree.location(pos, finding.length)}")
        if total > len(shown):
            lines.append("")
            lines.append(f"_{total - len(shown)} additional finding(s) omitted (cap: {max_findings})._")
    lines.extend(
        [
            "",
            "Advisory only: this pilot never blocks a merge. An intentional independent "
            "reference can be explained in the pull request or excluded with a "
            "`// clone-pilot: allow` marker in its first 20 lines; generated files are "
            "excluded automatically (see the script docstring).",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="merge-base commit/ref")
    parser.add_argument("--head", required=True, help="PR head commit/ref")
    parser.add_argument("--repo", default=".", help="git repository path")
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=DEFAULT_MIN_TOKENS,
        help=f"minimum repeated token block (default: {DEFAULT_MIN_TOKENS})",
    )
    parser.add_argument(
        "--max-findings",
        type=int,
        default=DEFAULT_MAX_FINDINGS,
        help=f"maximum findings printed (default: {DEFAULT_MAX_FINDINGS})",
    )
    parser.add_argument(
        "--summary", help="append the report to this file (e.g. $GITHUB_STEP_SUMMARY)"
    )
    args = parser.parse_args(argv)
    if args.min_tokens < 2:
        parser.error("--min-tokens must be at least 2")
    if args.max_findings < 1:
        parser.error("--max-findings must be at least 1")
    try:
        result = analyze(Path(args.repo), args.base, args.head, args.min_tokens)
    except GitError as exc:
        print(f"clone pilot: {exc}", file=sys.stderr)
        return 2
    report = format_report(result, args.max_findings)
    print(report)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as handle:
            handle.write(report + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
