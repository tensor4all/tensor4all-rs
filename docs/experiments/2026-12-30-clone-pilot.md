# Duplicated Rust block pilot (#1992)

The pilot compares a pull request's merge base with its head and reports exact
repeated Rust token blocks of at least 50 tokens where the head has more copies
than the base. Comments and formatting are ignored by lexing, while string,
byte, raw and char literals remain single tokens. It is advisory only: the
workflow has read-only contents permission, runs the script from the trusted
base revision, reads PR files as git blobs only, and never blocks a merge.

Exclusions, test/production labels and the intentional-reference escape hatch
(`// clone-pilot: allow` in the first 20 lines) are documented in
`scripts/check-clone-pilot.py`. Generated locations and headers are excluded;
the detector's own fixtures under `scripts/fixtures/clone-pilot/` are excluded.

## Historical sample

Thirteen recent first-parent merge commits on `main` (2026-12-30 tip
`511b59fcf6b4`), measured locally with `--min-tokens 50`:

| PR | Commit | Focus | Wall time | Findings (test / prod) |
|---|---|---|---:|---|
| #2009 | `3d994f44` | shared session ops | 10.0 s | 1 (1 / 0) |
| #2008 | `fad81ccd` | quanticstransform tests | 9.6 s | 0 |
| #2006 | `78d6eacd` | tensorbackend fixtures | 5.9 s | 0 |
| #1996 | `592fb14c` | treetci fixtures | 7.0 s | 0 |
| #2005 | `ae213222` | shared einsum labels | 17.7 s | 0 |
| #2002 | `01945ae3` | shared lower triangle | 6.7 s | 0 |
| #1997 | `d9f4549b` | shared QR helpers | 6.8 s | 4 (3 / 1) |
| #1995 | `b9972051` | canonical lane runner | 10.2 s | 3 (2 / 1) |
| #1993 | `85cd17ba` | lane fixtures | 9.6 s | 8 (8 / 0) |
| #1982 | `6c7a65f3` | SRC estimator cleanup | 6.8 s | 1 (0 / 1) |
| #1955 | `a00e299d` | discarded norm report | 11.8 s | 6 (3 / 3) |
| #1949 | `e541d271` | QR NaN rows | 6.6 s | 4 (4 / 0) |
| #1964 | `1bf526f2` | error.rs coverage | 6.3 s | 0 |

Total: 27 findings in 7/13 PRs (21 test, 6 production); runtime 5.9–17.7 s
(median 7.0 s) including tokenizing both trees. The tree is about 4.03M tokens
and 1.34k Rust files. Re-running after the review fixes left all counts and
match lengths unchanged.

## False-positive review

22 of 27 findings point at newly introduced duplicated code: copied test setup
or assertions, copied fixture builders, and one production error-mapping block
in #1995 copied from `lanes_map.rs` into the new lane runner. Some are
intentional independent test fixtures, but all are real new copies.

5 of 27 findings (19%) are declaration boilerplate rather than useful
duplication: a repeated function parameter list/generic header in #1982 (60
tokens) and #1997 (57 tokens), and repeated signature/`impl` headers in #1955
(84, 74 and 56 tokens). No finding came from unchanged copies, moves,
comment-only or formatting-only edits, generated files, or comment syntax in
literals; the fixture suite covers each of those cases.

Raising the threshold across all seven PRs with findings reduces noise but also
drops useful test duplicates: 27 findings at 50 tokens, 10 at 80 (including one
84-token signature false positive; the 56-token #2009 finding and all #1949
findings drop out), and 6 at 100 (zero declaration false positives, and all
#1949 test duplication lost).

## Recommendation

**Keep** as an advisory pilot at the 50-token default. It is fast enough for a
warning-only job, it distinguishes test and production findings, and its false
positives are confined to declaration/`impl` headers (19%) rather than to the
move/formatting/comment/generated cases the issue asked to avoid. Tune later
only if those headers become noisy, for example by ignoring matches confined to
declaration headers or by raising the default threshold.
