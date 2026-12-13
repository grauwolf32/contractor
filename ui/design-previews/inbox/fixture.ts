import shared from "../../../api/testdata/v1alpha1/valid/shared-config.json" with { type: "json" };
import {
  project,
  finding,
  findingSummary,
  findingSource,
  findingSourcePreview,
  workspace,
  audit,
  report,
} from "../../src/test/builders";
import { EVAL_FIXTURE_SESSION } from "../../src/test/evals-fixture";
import { ownerListResponse } from "../../src/test/owner-lists";
import {
  emptyPageOrNotFound,
  failure,
  json,
  page,
} from "../../src/test/responses";
import { projects as names, sample, unavailableReport } from "./sample";
const mode = new URLSearchParams(location.search).get("sample");
export const items = sample(mode);
const projects = Object.entries(names).map(([id, name]) =>
  project("project_" + id, { name }),
);
const now = Date.now();
const ago = (hours: number) => new Date(now - hours * 3600000).toISOString();
const findings = items
  .filter((i) => i.group === "decide")
  .map((i) =>
    finding(
      "project_" + i.project,
      i.key.split(":")[2]!,
      { createdAt: ago(i.hours), updatedAt: ago(i.hours) },
      { title: i.title, description: i.note, severity_suggestion: i.rating },
    ),
  );
const audits = items
  .filter((i) => i.group !== "decide")
  .map((i) =>
    audit("project_" + i.project, i.key.split(":")[1]!, i.state, {
      createdAt: ago(i.hours + 2),
      startedAt: ago(i.hours + 1),
      updatedAt: ago(i.hours),
      profile: {
        name: "consistency-review",
        version: "1",
        digest: "sha256:" + "c".repeat(64),
      },
      scope: { objective: i.title },
      ...(i.group === "unblock"
        ? {
            stopReason: {
              message: i.note,
              code:
                i.state === "paused"
                  ? "deadline_exhausted"
                  : "role_execution_not_retryable",
            },
          }
        : {}),
      ...(i.state === "paused"
        ? { pausedAt: ago(i.hours) }
        : i.state === "active"
          ? {}
          : { finishedAt: ago(i.hours) }),
    }),
  );
/** Simulate decisions in this tab only. No transport is used for any method. */
export async function sampleFetch(
  input: RequestInfo | URL,
  init?: RequestInit,
) {
  const request = new Request(input, init);
  const url = new URL(request.url),
    path = url.pathname;
  const [, , kind, id, , sub] = path.split("/");
  const f = findings.find((i) => i.findingId === sub && i.projectId === id);
  if (
    request.method === "PATCH" &&
    f &&
    path === "/v1/projects/" + id + "/findings/" + sub
  ) {
    const body = await request.json();
    const states = {
      true_positive: "confirmed",
      false_positive: "rejected",
      needs_evidence: "needs-evidence",
      duplicate: "duplicate",
      reopen: "proposed",
    } as const;
    const state = states[body.verdict as keyof typeof states];
    if (!state) return failure(400, "invalid_argument");
    Object.assign(f, {
      state,
      analystVerdict: body.verdict,
      analystSeverity: state === "confirmed" ? body.severity : null,
      duplicateTargetId: body.duplicateTargetId ?? null,
      rationale: body.rationale,
      actorId: "user_sample",
      assessedAt: new Date().toISOString(),
      revision: f.revision + 1,
    });
    return json({ finding: f, replayed: false }, 200, {
      ETag: '"' + f.revision + '"',
    });
  }
  if (request.method !== "GET")
    return failure(403, "forbidden", "Sample data only");
  if (path === "/v1/auth/session") return json(EVAL_FIXTURE_SESSION);
  if (path === "/v1/config") return json(shared);
  if (path === "/v1/queue/control")
    return json({ paused: false, revision: "0" }, 200, { ETag: '"0"' });
  if (path === "/v1/projects")
    return json(
      page(url.searchParams.get("kind") === "evaluation" ? [] : projects),
    );
  const owner = ownerListResponse(url, { projects, findings, audits });
  if (owner) return owner;
  if (kind === "projects") {
    const rows = findings.filter((i) => i.projectId === id);
    if (path.endsWith("/findings"))
      return json({ projectRevision: 1, ...page(rows.map(findingSummary)) });
    if (path.endsWith("/finding-sources")) {
      const key = url.searchParams.get("findingId");
      return json({
        projectRevision: 1,
        ...page(
          rows
            .filter((i) => !key || i.findingId === key)
            .map((i) => findingSourcePreview(findingSource(i))),
        ),
      });
    }
    if (path.includes("/finding-sources/")) {
      const item = rows.find((i) => i.firstReceiptId === sub);
      if (!item) return failure(404);
      return path.endsWith("/history")
        ? json({ projectRevision: 1, ...page([]) })
        : json(findingSource(item));
    }
    if (f && path.endsWith("/" + sub))
      return json(f, 200, { ETag: '"' + f.revision + '"' });
    if (path === "/v1/projects/" + id)
      return json(
        projects.find((p) => p.projectId === id),
        200,
        { ETag: '"1"' },
      );
  }
  const a = audits.find((c) => c.auditId === id);
  if (kind === "audits" && a) {
    const entry = items.find((i) => i.key.endsWith(":" + id))!;
    if (path.endsWith("/workspace")) {
      const done =
        entry.group === "running"
          ? entry.progress
          : entry.group === "ready"
            ? 10
            : 3;
      return json(
        workspace(a, {
          totalTasks: 10,
          completedTasks: done,
          pendingTasks: 10 - done,
        }),
      );
    }
    if (path.endsWith("/report")) {
      if (mode === "partial" && entry === unavailableReport)
        return failure(500);
      return json(
        report(a.auditId, "ready", {
          summary:
            "# " +
            entry.title +
            "\n\n" +
            entry.note +
            "\n\n## Scope\n\nTen sample records from " +
            names[entry.project] +
            " were reviewed.",
        }),
      );
    }
    if (path.endsWith("/" + id)) return json(a, 200, { ETag: '"1"' });
  }
  return emptyPageOrNotFound(request, url);
}
