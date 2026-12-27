"use strict";

const MARKER = "<!-- repository-rules-review -->";

function escapeReport(text, maxReportChars) {
  let value = text;
  if (value.length > maxReportChars) {
    value = value.slice(0, maxReportChars) + "\n...[truncated]";
  }
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/@/g, "@&#8203;");
}

function createCommentBody(reportText, maxReportChars) {
  let body = "## Repository rules review\n\n";
  if (reportText === null || reportText === undefined) {
    body += "Review step did not produce a report.\n";
  } else {
    body += "<pre>" + escapeReport(reportText, maxReportChars) + "</pre>\n";
  }
  return body + `\n${MARKER}`;
}

function hasOnlyLlmSkippedFinding(report) {
  return report?.verdict === "pass"
    && Array.isArray(report.findings)
    && report.findings.length === 1
    && report.findings[0]?.id === "llm-skipped"
    && report.findings[0]?.severity === "warn";
}

async function syncReviewComment({
  github,
  owner,
  repo,
  issueNumber,
  reportText,
  report,
  maxReportChars = 60000,
}) {
  const comments = await github.paginate(github.rest.issues.listComments, {
    owner,
    repo,
    issue_number: issueNumber,
    per_page: 100,
  });
  const existing = comments.find(
    (comment) => comment.user.type === "Bot" && comment.body.includes(MARKER)
  );

  if (!existing && hasOnlyLlmSkippedFinding(report)) {
    return { action: "skipped" };
  }

  const body = createCommentBody(reportText, maxReportChars);
  if (existing) {
    await github.rest.issues.updateComment({
      owner,
      repo,
      comment_id: existing.id,
      body,
    });
    return { action: "updated", commentId: existing.id };
  }

  await github.rest.issues.createComment({
    owner,
    repo,
    issue_number: issueNumber,
    body,
  });
  return { action: "created" };
}

module.exports = { createCommentBody, hasOnlyLlmSkippedFinding, syncReviewComment };
