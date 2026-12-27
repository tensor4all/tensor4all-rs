"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { syncReviewComment } = require("./post-review-comment.js");

function fakeGithub(comments = []) {
  const calls = [];
  const listComments = Symbol("listComments");
  const github = {
    rest: {
      issues: {
        listComments,
        updateComment: async (payload) => calls.push({ action: "updated", payload }),
        createComment: async (payload) => calls.push({ action: "created", payload }),
      },
    },
    paginate: async (endpoint, payload) => {
      assert.equal(endpoint, listComments);
      assert.equal(payload.per_page, 100);
      return comments;
    },
  };
  return { github, calls };
}

function baseArgs(github, overrides = {}) {
  return {
    github,
    owner: "tensor4all",
    repo: "tensor4all-rs",
    issueNumber: 42,
    reportText: "Verdict: pass\nFindings:\n- [warn] llm-skipped",
    report: {
      verdict: "pass",
      findings: [{ id: "llm-skipped", severity: "warn" }],
    },
    ...overrides,
  };
}

test("does not create a comment for a pass with only llm-skipped", async () => {
  const { github, calls } = fakeGithub();

  const result = await syncReviewComment(baseArgs(github));

  assert.deepEqual(result, { action: "skipped" });
  assert.deepEqual(calls, []);
});

test("creates a comment when another warning is present", async () => {
  const { github, calls } = fakeGithub();

  const result = await syncReviewComment(baseArgs(github, {
    report: {
      verdict: "pass",
      findings: [
        { id: "llm-skipped", severity: "warn" },
        { id: "file-growth", severity: "warn" },
      ],
    },
  }));

  assert.equal(result.action, "created");
  assert.equal(calls.length, 1);
  assert.equal(calls[0].action, "created");
});

test("creates a comment for a blocking finding", async () => {
  const { github, calls } = fakeGithub();

  const result = await syncReviewComment(baseArgs(github, {
    report: {
      verdict: "fail",
      findings: [{ id: "unsafe-change", severity: "block" }],
    },
  }));

  assert.equal(result.action, "created");
  assert.equal(calls.length, 1);
});

test("creates a fallback comment when the report is missing", async () => {
  const { github, calls } = fakeGithub();

  const result = await syncReviewComment(baseArgs(github, {
    reportText: null,
    report: null,
  }));

  assert.equal(result.action, "created");
  assert.match(calls[0].payload.body, /Review step did not produce a report/);
});

test("updates an existing comment when previous findings are resolved", async () => {
  const existingBody = "Repository rules review\n\n- [warn] old-finding\n\n<!-- repository-rules-review -->";
  const { github, calls } = fakeGithub([{
    id: 123,
    body: existingBody,
    user: { type: "Bot" },
  }]);

  const result = await syncReviewComment(baseArgs(github));

  assert.deepEqual(result, { action: "updated", commentId: 123 });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].action, "updated");
  assert.equal(calls[0].payload.comment_id, 123);
  assert.match(calls[0].payload.body, /llm-skipped/);
  assert.doesNotMatch(calls[0].payload.body, /old-finding/);
});
