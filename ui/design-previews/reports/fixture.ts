import shared from "../../../api/testdata/v1alpha1/valid/shared-config.json" with { type: "json" };
import {
  finding,
  findingSummary,
  audit,
  project,
  workspace,
  report,
} from "../../src/test/builders";
import { EVAL_FIXTURE_SESSION } from "../../src/test/evals-fixture";
import { ownerListResponse } from "../../src/test/owner-lists";
import {
  json,
  page,
  emptyPageOrNotFound,
  unavailableCostForURL,
  failure,
} from "../../src/test/responses";
import { projects as names, records, type State } from "./data";
const mode = (new URLSearchParams(location.search).get("sample") ??
  "normal") as State;
const rows = records(mode);
const projects = names.map(([key, name]) =>
  project("project_" + key, { name }),
);
const audits = rows.map((r) => {
  const updatedAt = new Date(Date.UTC(2026, 11, 13 - r.days, 10)).toISOString();
  return audit("project_" + r.project, "audit_" + r.id, "completed", {
    profile: {
      name: "consistency-review",
      version: "1",
      digest: "sha256:" + "1".repeat(64),
    },
    createdAt: updatedAt,
    startedAt: updatedAt,
    updatedAt,
    finishedAt: updatedAt,
    scope: { objective: r.name },
  });
});
export async function reviewFetch(
  input: RequestInfo | URL,
  init?: RequestInit,
) {
  const request = new Request(input, init);
  const url = new URL(request.url),
    path = url.pathname;
  if (request.method !== "GET")
    return failure(403, "forbidden", "Read-only sample.");
  if (path === "/v1/auth/session") return json(EVAL_FIXTURE_SESSION);
  if (path === "/v1/config") return json(shared);
  if (path === "/v1/projects")
    return json(
      page(url.searchParams.get("kind") === "evaluation" ? [] : projects),
    );
  const owner = ownerListResponse(url, { projects, audits });
  if (owner) return owner;
  const a = audits.find((a) => a.auditId === path.split("/")[3]);
  const p = projects.find((p) => p.projectId === path.split("/")[3]);
  if (p) return json(p, 200, { ETag: '"1"' });
  if (a) {
    const r = rows.find((r) => "audit_" + r.id === a.auditId)!;
    if (path.endsWith("/workspace"))
      return r.missing
        ? failure(500)
        : json(
            workspace(a, {
              findings: r.pending + r.confirmed.length,
              needsReviewFindings: r.pending,
              gaps: r.gaps.length,
            }),
          );
    if (path.endsWith("/findings")) {
      if (r.missing) return failure(500);
      const issues = Array.from(
        { length: r.confirmed.length + r.pending },
        (_, i) => {
          const level = r.confirmed[i]?.toLowerCase() as
            "medium" | "high" | "low" | undefined;
          return findingSummary(
            finding(
              a.projectId,
              "finding_" + r.id + "_" + i,
              level
                ? {
                    state: "confirmed",
                    analystVerdict: "true_positive",
                    analystSeverity: level,
                  }
                : {},
              {
                title: "Sample observation " + (i + 1),
                description: "Review pending.",
              },
            ),
          );
        },
      );
      return json({
        ...page(issues),
        auditRevision: a.revision,
        projectRevision: 1,
        asOf: a.updatedAt,
      });
    }
    if (path.endsWith("/report"))
      return json(
        report(a.auditId, "ready", {
          summary:
            "# " +
            r.name +
            "\n\n" +
            r.summary +
            "\n\n## Coverage\n\n" +
            (r.gaps.join(" ") || "No gaps recorded in this report."),
        }),
      );
    if (path.endsWith("/llm-cost"))
      return json(unavailableCostForURL("GET", url));
    if (path.endsWith(a.auditId)) return json(a, 200, { ETag: '"1"' });
  }
  return emptyPageOrNotFound(request, url);
}
