import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import {
  ARTIFACT_STORAGE_TIMESTAMPS,
  workspace,
  findingSummary,
} from "../../test/builders";
import { deferred } from "../../test/deferred";
import { costFixture } from "../../test/llm-cost-fixtures";
import { ownerListResponse } from "../../test/owner-lists";

import type { ArtifactMetadata } from "../../api/artifacts";
import type { Audit, AuditProfile, ProjectFinding } from "../../api/audits";
import type { Project } from "../../api/projects";
import { queryKeys } from "../../api/query-keys";
import type { RunSummary } from "../../api/runs";
import type { WorkflowSummary } from "../../api/workflows";
import { createApplicationQueryClient } from "../../app/query-client";
import { renderApplication } from "../../test/application";
import { stageContract } from "../../test/builders-execution";
import { fakeServer } from "../../test/fake-server";
import { renderWithAPI, testAPI, testSession } from "../../test/render";
import {
  bytes,
  conflict,
  failure,
  json,
  page,
  emptyPageOrNotFound,
} from "../../test/responses";
import { auditFixture, projectFixture } from "../../test/shell-harness";
import { makeFinding } from "../decisions/test-support";
import { OVERVIEW_POLL_MS, usePossibleIssuesToReview } from "./overview-data";
import { MATERIAL_KIND_ORDER, materialKindOf } from "../artifacts/kinds";

const DIGEST = `sha256:${"a".repeat(64)}`;
const RECENT = new Date(Date.now() - 5 * 60_000).toISOString();

function check(
  projectId: string,
  auditId: string,
  state: Audit["state"],
  profile = "openapi-operation-trace",
  extra: Partial<Audit> = {},
): Audit {
  const base = auditFixture(projectId, auditId, state);
  return {
    ...base,
    profile: { ...base.profile, name: profile },
    updatedAt: RECENT,
    ...extra,
  };
}

function finding(projectId: string, findingId: string, title: string) {
  return makeFinding(
    { projectId, findingId, createdAt: RECENT },
    { title, subject: { kind: "operation", key: "GET /orders/{id}" } },
  );
}

function material(
  namespace: string,
  name: string,
  mediaType: string,
): ArtifactMetadata {
  return {
    canUploadNewVersion: true,
    storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
    artifact: { namespace, name, revision: `${name}-r1` },
    mediaType,
    size: 2048,
    current: true,
    frozen: false,
    createdAt: RECENT,
  };
}

function run(
  runId: string,
  state: RunSummary["state"],
  labels: Record<string, string> = {},
): RunSummary {
  return {
    runId,
    projectId: "project_a",
    workflow: "openapi-from-source@1",
    state,
    deletable: true,
    labels,
    createdAt: RECENT,
    updatedAt: RECENT,
    ...(state === "succeeded" ? { finishedAt: RECENT } : {}),
  };
}

const profileBase: Omit<AuditProfile, "ref" | "inputs"> = {
  limits: {
    max_tasks: 10,
    max_iterations: 1,
    max_tasks_per_iteration: 10,
    batch_size: 1,
    max_submitted_runs: 30,
    max_attempts: 3,
    deadline_seconds: 600,
    max_evidence_bytes: 1048576,
    max_hypotheses: 128,
    max_hypothesis_revisions: 10,
    max_hypothesis_bytes: 32768,
  },
  policy: { active_operations: "prohibited" },
};

const workflow: WorkflowSummary = {
  ref: { name: "openapi-from-source", version: "1" },
  entryStage: "analyze",
  parameters: {},
  inputs: { source: { required: true, mediaTypes: ["application/zip"] } },
  outputs: {
    openapi: {
      required: true,
      mediaTypes: ["application/yaml"],
      primary: true,
    },
  },
};

interface FakeServer {
  price?: (projectId: string) => Response;
  projects: Project[];
  projectPage?: (url: URL) => Response;
  ownerFindings?: (url: URL) => Response;
  audits?: Record<string, Audit[]>;
  /** Checks of a project have a further page. */
  moreAudits?: boolean;
  findings?: Record<string, ProjectFinding[]>;
  runs?: RunSummary[];
  outputs?: Record<string, Record<string, unknown>>;
  artifacts?: ArtifactMetadata[];
  profiles?: AuditProfile[];
  outputRead?: (request: Request, url: URL) => Response;
  workflowUnavailable?: boolean;
  capabilities?: Parameters<typeof testSession>[0];
  /** Answers POST /v1/projects. */
  createProject?: (request: Request) => Response | Promise<Response>;
  /** Answers PATCH /v1/projects/:projectId. */
  updateProject?: (request: Request) => Response | Promise<Response>;
  /** Answers POST /v1/audits/:auditId/{start,pause,resume,cancel}. */
  mutateAudit?: (auditId: string, action: string) => Response;
  /** Holds a check's possible-issue read until the promise settles. */
  holdFindings?: (auditId: string) => Promise<void> | undefined;
  /** Leaves every read of a project's checks unanswered while true. */
  holdAudits?: () => boolean;
}

function serve(server: FakeServer) {
  const requests: Request[] = [];
  const { api } = testAPI(
    fakeServer({}, async (request, url) => {
      requests.push(request.clone());
      const path = url.pathname;
      if (path === "/v1/eval-experiments")
        return json({ items: [], page: { hasMore: false, nextCursor: null } });
      if (
        server.price &&
        path.startsWith("/v1/projects/") &&
        path.endsWith("/llm-cost")
      )
        return server.price(path.split("/")[3]!);
      if (
        path.startsWith("/v1/runs/") &&
        path.includes("/artifacts/") &&
        server.outputRead
      )
        return server.outputRead(request, url);
      if (path === "/v1/audits" && server.holdAudits?.())
        await new Promise(() => {});
      if (path === "/v1/findings" && server.ownerFindings)
        return server.ownerFindings(url);
      if (path === "/v1/findings")
        await Promise.all(
          Object.keys(server.findings ?? {}).map((id) =>
            server.holdFindings?.(id),
          ),
        );
      const ownerResponse = ownerListResponse(url, {
        projects: server.projects,
        audits: Object.values(server.audits ?? {}).flat(),
        findings: Object.values(server.findings ?? {}).flat(),
      });
      if (ownerResponse !== undefined) return ownerResponse;
      const query = url.searchParams;
      if (path === "/v1/projects" && request.method === "POST") {
        if (server.createProject === undefined)
          throw new Error("unexpected POST /v1/projects");
        return server.createProject(request);
      }
      if (path === "/v1/projects")
        return server.projectPage?.(url) ?? json(page(server.projects));
      let match = /^\/v1\/projects\/([^/]+)$/.exec(path);
      if (match !== null && request.method === "PATCH") {
        if (server.updateProject === undefined)
          throw new Error(`unexpected PATCH ${path}`);
        return server.updateProject(request);
      }
      if (match !== null) {
        const found = server.projects.find(
          (candidate) => candidate.projectId === match![1],
        );
        return found === undefined
          ? failure(404, "not_found", "not found")
          : json(found, 200, { ETag: `"${found.revision}"` });
      }
      match = /^\/v1\/projects\/([^/]+)\/audits$/.exec(path);
      if (match !== null) {
        if (server.holdAudits?.() === true)
          return new Promise<Response>(() => undefined);
        const state = query.get("state");
        const items = (server.audits?.[match[1]!] ?? []).filter(
          (audit) => state === null || audit.state === state,
        );
        return json(
          page(
            items,
            server.moreAudits === true && state === null ? "next" : undefined,
          ),
        );
      }
      match = /^\/v1\/audits\/([^/]+)\/(start|pause|resume|cancel)$/.exec(path);
      if (match !== null && request.method === "POST") {
        if (server.mutateAudit === undefined)
          throw new Error(`unexpected POST ${path}`);
        return server.mutateAudit(match[1]!, match[2]!);
      }
      match = /^\/v1\/audits\/([^/]+)\/workspace$/.exec(path);
      if (match !== null) {
        const auditId = match[1];
        const audit = Object.values(server.audits ?? {})
          .flat()
          .find((item) => item.auditId === auditId);
        return audit
          ? json(
              workspace(audit, {
                totalTasks: 1,
                completedTasks: 1,
                findings: 1,
                needsReviewFindings: 1,
              }),
            )
          : failure(404);
      }
      match = /^\/v1\/audits\/([^/]+)$/.exec(path);
      if (match !== null && request.method === "GET") {
        const auditId = match[1];
        const found = Object.values(server.audits ?? {})
          .flat()
          .find((audit) => audit.auditId === auditId);
        return found === undefined
          ? failure(404, "not_found", "not found")
          : json(found, 200, { ETag: `"${found.revision}"` });
      }
      match = /^\/v1\/projects\/([^/]+)\/findings$/.exec(path);
      if (match !== null) {
        await Promise.all(
          Object.keys(server.findings ?? {}).map((id) =>
            server.holdFindings?.(id),
          ),
        );
        const items = Object.values(server.findings ?? {})
          .flat()
          .filter((f) => f.projectId === match![1]);
        return json({
          items: items.map(findingSummary),
          projectRevision: 1,
          page: { hasMore: false },
        });
      }
      match = /^\/v1\/audits\/([^/]+)\/(findings|reviews)$/.exec(path);
      if (match !== null) {
        if (match[2] === "findings") await server.holdFindings?.(match[1]!);
        const items =
          match[2] === "findings" && query.get("state") === "proposed"
            ? (server.findings?.[match[1]!] ?? [])
            : [];
        return json({
          ...page(items.map((f) => findingSummary(f))),
          projectRevision: 1,
          auditRevision: 1,
          asOf: RECENT,
        });
      }
      match = /^\/v1\/projects\/([^/]+)\/runs$/.exec(path);
      if (match !== null) {
        const state = query.get("state");
        const limit = Number(query.get("limit") ?? "50");
        return json(
          page(
            (server.runs ?? [])
              .filter((item) => state === null || item.state === state)
              .slice(0, limit),
          ),
        );
      }
      match = /^\/v1\/runs\/([^/]+)$/.exec(path);
      if (match !== null) {
        const summary = (server.runs ?? []).find(
          (item) => item.runId === match![1],
        );
        return json({
          ...summary,
          runtimeLabels: [],
          runtimeConfiguration: {
            default: {
              label: "default",
              bindingRevision: "1",
              config: { name: "empty", version: "1", digest: DIGEST },
            },
            labels: [],
          },
          attempts: [],
          transitions: [],
          outputs: server.outputs?.[match[1]!] ?? {},
          outputPublications: [],
        });
      }
      if (path === "/v1/workflows") return json(page([workflow]));
      if (path === "/v1/workflows/openapi-from-source/versions/1")
        return server.workflowUnavailable
          ? failure(404, "not_found", "Workflow unavailable")
          : json({ ...workflow, stages: { analyze: stageContract() } });
      match = /^\/v1\/projects\/([^/]+)\/artifacts$/.exec(path);
      if (match !== null) {
        const namespace = query.get("namespace");
        const limit = Number(query.get("limit") ?? "50");
        const items = (server.artifacts ?? []).filter(
          (item) => namespace === null || item.artifact.namespace === namespace,
        );
        if (query.get("order") === "material")
          items.sort(
            (a, b) =>
              MATERIAL_KIND_ORDER.indexOf(materialKindOf(a)) -
              MATERIAL_KIND_ORDER.indexOf(materialKindOf(b)),
          );
        return json(
          page(
            items.slice(0, limit),
            items.length > limit ? "next" : undefined,
          ),
        );
      }
      if (path === "/v1/audit-profiles")
        return json(page(server.profiles ?? []));
      return emptyPageOrNotFound(request, url);
    }),
  );
  return { api, requests };
}

/** Renders the application at `path`, after `earlier` history entries. */
function renderAt(server: FakeServer, path: string, earlier: string[] = []) {
  const { api, requests } = serve(server);
  const queryClient = createApplicationQueryClient();
  const { router, user } = renderApplication(path, {
    api,
    history: earlier,
    queryClient,
    capabilities: server.capabilities,
  });
  return { router, requests, queryClient, user };
}

/** GET requests to `pathname`. */
function reads(requests: Request[], pathname: string) {
  return requests.filter(
    (request) =>
      request.method === "GET" && new URL(request.url).pathname === pathname,
  ).length;
}

const projectA = projectFixture("project_a", {
  name: "Project A",
  description: "Shop and mechanic APIs",
});
const projectB = projectFixture("project_b", { name: "Project B" });
const projectC = projectFixture("project_c", { name: "Project C" });

describe("Project portfolio", () => {
  it("keeps precise sub-cent amounts, missing data and explicit zero distinct", async () => {
    const prices = new Map([
      ["project_a", "0.006"],
      ["project_b", "0.006"],
      ["project_c", "0"],
    ]);
    const { user } = renderAt(
      {
        projects: [
          projectA,
          projectB,
          projectC,
          projectFixture("project_d", { name: "Unpriced" }),
        ],
        price: (id) => {
          const amount = prices.get(id);
          if (amount === undefined)
            return failure(503, "storage_transaction_conflict");
          const value = costFixture("project", id);
          return json({
            ...value,
            amount,
            checksAmount: amount,
            standaloneAmount: "0",
            basis: id === "project_b" ? "estimated" : "reported",
            activity: [{ ...value.activity[0], amount }],
            models: [{ ...value.models[0], amount }],
          });
        },
      },
      "/projects",
    );
    const area = within(
      await screen.findByRole("region", { name: "Project portfolio" }),
    );
    const spend = await area.findByRole("button", {
      name: /Known LLM spend.*0.01.*3 of 4.*Partial.*Mixed sources/,
    });
    await user.click(spend);
    expect(area.getAllByText("<$0.01")).toHaveLength(2);
    expect(area.getByText("$0.00")).toBeVisible();
    expect(area.getByText("Unavailable")).toBeVisible();
    expect(area.getByRole("button", { name: "Retry prices" })).toBeEnabled();
  });
  it("keeps an incomplete empty inventory distinct from a new account", async () => {
    renderAt(
      {
        projects: [],
        projectPage: () => failure(503, "storage_transaction_conflict"),
      },
      "/projects",
    );
    expect(
      await screen.findByText(/Project inventory unavailable/),
    ).toBeVisible();
    expect(screen.queryByText("Create your first project")).toBeNull();
  });
});

describe("Projects list pane", () => {
  it.each([true, false])(
    "keeps truncated counts visible even for empty windows (match %s)",
    async (match) => {
      renderAt(
        {
          projects: [projectA],
          ownerFindings: (url) => {
            const index = Number(url.searchParams.get("cursor") ?? 0);
            return json(
              page(
                match
                  ? [
                      findingSummary(
                        finding("project_a", "id_" + index, "Item"),
                      ),
                    ]
                  : [],
                String(index + 1),
              ),
            );
          },
        },
        "/projects",
      );
      expect(
        await screen.findByText(/Only some activity was loaded/),
      ).toBeVisible();
      const row = screen
        .getByRole("link", { name: "Project A" })
        .closest("li")!;
      if (match) expect(row).toHaveTextContent("20+ possible issues to review");
      else expect(row).not.toHaveTextContent("0 possible issues");
    },
  );

  it("restarts the Overview from the head after a stale continuation and replaces the old revision", async () => {
    // Control the observer's poll clock only. Network promises and React
    // notifications must settle independently of that clock.
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    try {
      const cursors: (string | null)[] = [];
      const server = fakeServer({
        "GET /v1/projects/{projectId}/findings": ({ url }) => {
          cursors.push(url.searchParams.get("cursor"));
          if (cursors.length === 2) return conflict();
          const first = cursors.length === 1;
          return json({
            ...page(
              [
                findingSummary(
                  finding("project_a", first ? "old" : "new", "Item"),
                ),
              ],
              first ? "stale" : undefined,
            ),
            projectRevision: first ? 1 : 2,
          });
        },
      });
      function Count() {
        const data = usePossibleIssuesToReview("project_a");
        return (
          <p>
            {data.partial ? "partial" : "complete"}{" "}
            {data.items.map((v) => v.findingId).join(",")}
          </p>
        );
      }
      const view = renderWithAPI(<Count />, { server });
      expect(await screen.findByText("partial old")).toBeVisible();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(OVERVIEW_POLL_MS);
      });
      expect(cursors).toEqual([null, "stale"]);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(OVERVIEW_POLL_MS);
      });
      expect(await screen.findByText("complete new")).toBeVisible();
      expect(cursors).toEqual([null, "stale", null]);
      view.unmount();
    } finally {
      vi.useRealTimers();
    }
  });
  it("counts a project's possible issues as its overview does", async () => {
    const { router } = renderAt(
      {
        projects: [projectA],
        audits: {
          project_a: [
            check("project_a", "audit_running", "active"),
            check("project_a", "audit_done", "completed"),
          ],
        },
        findings: {
          audit_running: [finding("project_a", "finding_1", "First")],
          audit_done: [
            finding("project_a", "finding_2", "Second"),
            finding("project_a", "finding_3", "Third"),
          ],
        },
      },
      "/projects/project_a",
    );
    const glance = await screen.findByRole("region", { name: "At a glance" });
    await within(glance).findByRole("link", { name: "3 to review" });
    const row = screen.getByRole("link", { name: "Project A" }).closest("li")!;
    await waitFor(() =>
      expect(row).toHaveTextContent("3 possible issues to review"),
    );
    expect(router.state.location.pathname).toBe("/projects/project_a");
  });

  it("keeps the selection in the path and moves it with J and K where the section has no list", async () => {
    const { router, user } = renderAt(
      { projects: [projectA, projectB, projectC] },
      "/projects/project_a",
    );
    await screen.findByRole("heading", { name: "Project A", level: 2 });
    expect(screen.getByRole("link", { name: "Project A" })).toHaveAttribute(
      "aria-current",
      "true",
    );
    await user.keyboard("j");
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_b"),
    );
    expect(
      await screen.findByRole("heading", { name: "Project B", level: 2 }),
    ).toBeVisible();
    expect(screen.getByRole("link", { name: "Project B" })).toHaveAttribute(
      "aria-current",
      "true",
    );
    await user.keyboard("k");
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_a"),
    );
    // Runs has its own list: J and K stay with the section.
    await act(() => router.navigate("/projects/project_a/runs"));
    await screen.findByRole("group", { name: "Run views" });
    await user.keyboard("j");
    expect(router.state.location.pathname).toBe("/projects/project_a/runs");
  });

  it("keeps J and K from leaving an unsaved draft", async () => {
    const { router, user } = renderAt(
      { projects: [projectA, projectB] },
      "/projects/project_a/settings",
    );
    await screen.findByRole("region", { name: "Project details" });
    await user.click(screen.getByRole("button", { name: "Edit metadata" }));
    await user.type(screen.getByLabelText("Name"), " renamed");
    // Focus leaves the field: the draft is still unsaved.
    await user.click(screen.getByRole("heading", { name: "Live target" }));
    await user.keyboard("j");
    expect(router.state.location.pathname).toBe("/projects/project_a/settings");
    expect(screen.getByLabelText("Name")).toHaveValue("Project A renamed");
    expect(screen.queryByText(/move between projects/)).toBeNull();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await user.keyboard("j");
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_b"),
    );

    // An objective typed into the composer is a draft as well.
    await act(() => router.navigate("/projects/project_a"));
    const objective = await screen.findByRole("textbox", {
      name: "What do you want to check?",
    });
    await user.type(objective, "Can one customer read another's orders?");
    await user.click(
      within(screen.getByRole("region", { name: "Timeline" })).getByText(
        "Timeline",
      ),
    );
    await user.keyboard("j");
    expect(router.state.location.pathname).toBe("/projects/project_a");
    await user.clear(objective);
    await user.click(
      within(screen.getByRole("region", { name: "Timeline" })).getByText(
        "Timeline",
      ),
    );
    await user.keyboard("j");
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_b"),
    );
  });

  it("keeps the list pane mounted while a project is chosen", async () => {
    const { router, user } = renderAt(
      { projects: [projectA, projectB, projectC] },
      "/projects",
    );
    const filter = await screen.findByRole("searchbox", {
      name: "Filter projects",
    });
    await user.type(filter, "project");
    await user.click(screen.getByRole("link", { name: "Project B" }));
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_b"),
    );
    expect(
      await screen.findByRole("heading", { name: "Project B", level: 2 }),
    ).toBeVisible();
    // Same component for /projects and /projects/:projectId: the list keeps
    // its state.
    expect(
      screen.getByRole("searchbox", { name: "Filter projects" }),
    ).toHaveValue("project");
    expect(screen.getByRole("link", { name: "Project B" })).toHaveAttribute(
      "aria-current",
      "true",
    );
  });

  it("refreshes the list on request", async () => {
    const { requests, user } = renderAt({ projects: [projectA] }, "/projects");
    await screen.findByRole("link", { name: "Project A" });
    const listReads = () =>
      requests.filter(
        (request) =>
          new URL(request.url).pathname === "/v1/projects" &&
          request.method === "GET",
      ).length;
    const before = listReads();
    await user.click(screen.getByRole("button", { name: "Refresh projects" }));
    await waitFor(() => expect(listReads()).toBeGreaterThan(before));
  });

  it("distinguishes generated names and keeps the full value searchable", async () => {
    const name = `eval-${"a".repeat(24)}bcdef012${"b".repeat(32)}`;
    const { user } = renderAt(
      { projects: [projectFixture("project_eval", { name }), projectA] },
      "/projects",
    );
    const link = await screen.findByRole("link", { name });
    expect(within(link).getByTitle(name)).toBeVisible();
    expect(within(link).getByText("eval-aaaaaaa…bbbbbbbb")).toBeVisible();
    await user.type(
      screen.getByRole("searchbox", { name: "Filter projects" }),
      "bcdef012",
    );
    expect(await screen.findByRole("link", { name })).toBeVisible();
    expect(screen.queryByRole("link", { name: "Project A" })).toBeNull();
  });

  it("filters the loaded projects by name", async () => {
    const { user } = renderAt(
      { projects: [projectA, projectB, projectC] },
      "/projects",
    );
    await screen.findByRole("link", { name: "Project B" });
    await user.type(
      screen.getByRole("searchbox", { name: "Filter projects" }),
      "project b",
    );
    expect(screen.getByRole("link", { name: "Project B" })).toBeVisible();
    expect(screen.queryByRole("link", { name: "Project A" })).toBeNull();
    expect(screen.getByText("1 of 3 projects")).toBeVisible();
  });
});

describe("New project", () => {
  const created = projectFixture("project_new", { name: "Payment service" });

  function createdResponse(server: FakeServer): Response {
    server.projects = [created, ...server.projects];
    return json(created, 201, { ETag: '"1"' });
  }

  it("replaces ?new=1 once the project exists, so Back does not reopen the dialog", async () => {
    const server: FakeServer = {
      projects: [projectA],
      createProject: () => createdResponse(server),
    };
    const { router, user } = renderAt(server, "/projects?new=1", ["/projects"]);
    const dialog = await screen.findByRole("dialog", { name: "New project" });
    await user.type(within(dialog).getByLabelText("Name"), "Payment service");
    await user.click(
      within(dialog).getByRole("button", { name: "Create project" }),
    );
    expect(
      await screen.findByRole("heading", {
        name: "Payment service",
        level: 2,
      }),
    ).toBeVisible();
    expect(router.state.location.pathname).toBe("/projects/project_new");
    expect(router.state.historyAction).toBe("REPLACE");
    expect(screen.queryByRole("dialog")).toBeNull();
    await act(() => router.navigate(-1));
    expect(await screen.findByText("Portfolio overview")).toBeVisible();
    expect(router.state.location.pathname).toBe("/projects");
    expect(router.state.location.search).toBe("");
    expect(screen.queryByRole("dialog", { name: "New project" })).toBeNull();
  });

  it("reuses the Idempotency-Key after the dialog was closed and opened again", async () => {
    const creates: Request[] = [];
    let unavailable = true;
    const server: FakeServer = {
      projects: [projectA],
      createProject: (request) => {
        creates.push(request.clone());
        return unavailable
          ? json(
              {
                code: "storage_transaction_conflict",
                message: "Project store unavailable",
                retryable: true,
              },
              503,
            )
          : createdResponse(server);
      },
    };
    const { router, user } = renderAt(server, "/projects");
    async function submitNewProject() {
      await user.click(
        (await screen.findAllByRole("button", { name: "New project" }))[0]!,
      );
      const dialog = screen.getByRole("dialog", { name: "New project" });
      await user.type(within(dialog).getByLabelText("Name"), "Payment service");
      await user.type(within(dialog).getByLabelText("Description"), "Shop");
      await user.click(
        within(dialog).getByRole("button", { name: "Create project" }),
      );
      return dialog;
    }
    const dialog = await submitNewProject();
    expect(
      await within(dialog).findByText("Project store unavailable"),
    ).toBeVisible();
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    // The response was lost: the same request again carries the same key.
    unavailable = false;
    await submitNewProject();
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_new"),
    );
    expect(creates).toHaveLength(2);
    expect(creates[1]?.headers.get("Idempotency-Key")).toBe(
      creates[0]?.headers.get("Idempotency-Key"),
    );
    // Once a project exists, the same values make a new request.
    await submitNewProject();
    await waitFor(() => expect(creates).toHaveLength(3));
    expect(creates[2]?.headers.get("Idempotency-Key")).not.toBe(
      creates[1]?.headers.get("Idempotency-Key"),
    );
  });

  it("opens the new project without waiting for every cross-project list", async () => {
    let created = false;
    const server: FakeServer = {
      projects: [projectA],
      // After the write, no project's checks answer (a slow Server).
      holdAudits: () => created,
      createProject: () => {
        created = true;
        return createdResponse(server);
      },
    };
    const { router, user } = renderAt(server, "/projects?new=1");
    const dialog = await screen.findByRole("dialog", { name: "New project" });
    await user.type(within(dialog).getByLabelText("Name"), "Payment service");
    await user.click(
      within(dialog).getByRole("button", { name: "Create project" }),
    );
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_new"),
    );
  });
});

describe("Project deletion progress", () => {
  it.each([
    ["draining", "Waiting for Runtime release", 1],
    ["purging_runs", "Removing Run history", 2],
  ] as const)(
    "lists the phases done and the current one while %s",
    async (phase, heading, current) => {
      const deleting = projectFixture("project_d", {
        name: "Project D",
        lifecycle: "deleting",
        revision: "2",
        deletion: { phase, requestedAt: RECENT },
      });
      renderAt({ projects: [deleting] }, "/projects/project_d");
      expect(
        await screen.findByRole("heading", { name: heading }),
      ).toBeVisible();
      const phases = within(
        screen.getByRole("list", { name: "Deletion phases" }),
      ).getAllByRole("listitem");
      expect(phases.map((item) => item.textContent)).toEqual(
        [
          "Cancelling active Runs",
          "Waiting for Runtime release",
          "Removing Run history",
          "Removing Project Artifacts",
        ].map((label, index) => (index < current ? `${label}, done` : label)),
      );
      phases.forEach((item, index) => {
        if (index === current)
          expect(item).toHaveAttribute("aria-current", "step");
        else expect(item).not.toHaveAttribute("aria-current");
      });
    },
  );
});

describe("Project sections", () => {
  it.each([
    ["", "Overview"],
    ["artifacts", "Materials"],
    ["audits", "Checks"],
    ["findings", "Issues"],
    ["facts", "Facts"],
    ["settings", "Settings"],
    ["runs", "Runs"],
    ["workflows", "Workflows"],
  ])("opens /projects/project_a/%s directly as %s", async (segment, label) => {
    renderAt(
      { projects: [projectA] },
      `/projects/project_a${segment === "" ? "" : `/${segment}`}`,
    );
    const nav = await screen.findByRole("navigation", {
      name: "Project sections",
    });
    await waitFor(() =>
      expect(within(nav).getByRole("link", { name: label })).toHaveAttribute(
        "aria-current",
        "page",
      ),
    );
    expect(within(nav).getAllByRole("link")).toHaveLength(8);
  });

  it("keeps all eight labelled destinations in one navigation", async () => {
    const { router, user } = renderAt(
      { projects: [projectA] },
      "/projects/project_a",
    );
    const nav = await screen.findByRole("navigation", {
      name: "Project sections",
    });
    expect(
      within(nav)
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual([
      "Overview",
      "Materials",
      "Checks",
      "Issues",
      "Facts",
      "Settings",
      "Runs",
      "Workflows",
    ]);
    expect(within(nav).queryByText("Advanced")).toBeNull();
    await user.click(within(nav).getByRole("link", { name: "Issues" }));
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_a/findings",
      ),
    );
    expect(screen.getByText("Project ID")).toBeVisible();
    expect(
      screen.getByRole("button", { name: "Copy project ID" }),
    ).toBeVisible();
  });
});

describe("Project overview", () => {
  const overviewServer: FakeServer = {
    projects: [projectA],
    audits: {
      project_a: [
        check("project_a", "audit_running", "active"),
        check("project_a", "audit_wait", "paused", "source-checklist"),
        check(
          "project_a",
          "audit_done",
          "completed",
          "owasp-top10-2025-source-risk",
          {
            finishedAt: RECENT,
          },
        ),
      ],
    },
    findings: {
      audit_running: [finding("project_a", "finding_1", "Order IDOR")],
      audit_done: [
        finding("project_a", "finding_2", "SQL in search"),
        finding("project_a", "finding_3", "Hard-coded key"),
      ],
    },
    runs: [
      run("run_ok", "succeeded"),
      run("run_missing", "succeeded"),
      run("run_item", "running", { "audit.id": "audit_running" }),
    ],
    outputs: {
      run_ok: {
        openapi: { namespace: "outputs", name: "openapi", revision: "r1" },
      },
    },
    artifacts: [
      material("sources", "shop", "application/zip"),
      material("openapi", "shop-api", "application/yaml"),
    ],
    profiles: [
      {
        ...profileBase,
        ref: { name: "openapi-operation-trace", version: "1", digest: DIGEST },
        inputs: {
          openapi: { required: true, media_types: ["application/yaml"] },
          source: { required: true, media_types: ["application/zip"] },
        },
      },
      {
        ...profileBase,
        ref: {
          name: "owasp-wstg-4-2-active-http",
          version: "1",
          digest: DIGEST,
        },
        inputs: {
          source: { required: true, media_types: ["application/zip"] },
        },
        policy: { active_operations: "allowed" },
      },
      {
        ...profileBase,
        ref: { name: "docs-review", version: "1", digest: DIGEST },
        inputs: { docs: { required: true, media_types: ["text/markdown"] } },
      },
    ],
  };

  it("reads just the selected outcome and keeps the new objective on switch", async () => {
    const { user, requests } = renderAt(overviewServer, "/projects/project_a");
    const panel = within(
      await screen.findByRole("region", { name: "Check outcome" }),
    );
    expect(await panel.findByText("1 issue needs a decision")).toBeVisible();
    expect(reads(requests, "/v1/audits/audit_done/workspace")).toBe(0);
    const objective = screen.getByRole("textbox", {
      name: "What do you want to check?",
    });
    await user.type(objective, "Draft");
    await user.click(panel.getByRole("button", { name: "Team brief" }));
    await user.selectOptions(
      panel.getByRole("combobox", { name: "Recent checks" }),
      "audit_done",
    );
    expect(
      await panel.findByRole("link", { name: "Review issues" }),
    ).toHaveAttribute("href", "/projects/project_a/audits/audit_done/findings");
    expect(panel.getByRole("link", { name: "View report" })).toHaveAttribute(
      "href",
      "/reports/audit_done",
    );
    expect(panel.queryByRole("button", { name: "Copy brief" })).toBeNull();
    expect(objective).toHaveValue("Draft");
    expect(reads(requests, "/v1/audits/audit_done/workspace")).toBe(1);
    expect(reads(requests, "/v1/audits/audit_wait/workspace")).toBe(0);
  });

  it("keeps the composer first for draft-only projects", async () => {
    renderAt(
      {
        projects: [projectA],
        audits: { project_a: [check("project_a", "audit_draft", "draft")] },
      },
      "/projects/project_a",
    );
    expect(
      await screen.findByRole("textbox", {
        name: "What do you want to check?",
      }),
    ).toBeVisible();
    expect(screen.queryByRole("region", { name: "Check outcome" })).toBeNull();
  });
  it("counts possible issues of every listed check and links each cell", async () => {
    renderAt(overviewServer, "/projects/project_a");
    const glance = await screen.findByRole("region", { name: "At a glance" });
    expect(
      await within(glance).findByRole("link", { name: "3 to review" }),
    ).toHaveAttribute("href", "/issues?project=project_a");
    expect(
      within(glance).getByRole("link", { name: "1 running" }),
    ).toHaveAttribute("href", "/projects/project_a/audits");
    expect(within(glance).queryByText(/waiting for you/)).toBeNull();
    expect(
      await within(glance).findByRole("link", { name: "2 materials" }),
    ).toHaveAttribute("href", "/projects/project_a/artifacts");
    expect(within(glance).getByText("Source code, API spec")).toBeVisible();
    expect(within(glance).queryByText(/newest checks/)).toBeNull();
  });

  it("says when the count covers only the newest checks", async () => {
    renderAt({ ...overviewServer, moreAudits: true }, "/projects/project_a");
    const glance = await screen.findByRole("region", { name: "At a glance" });
    await within(glance).findByRole("link", { name: "3 to review" });
    expect(
      within(glance).getAllByText("In the 50 newest checks")[0]!,
    ).toBeVisible();
  });

  it("starts a check with the objective and offers check types whose formats match", async () => {
    const { router, user, requests } = renderAt(
      overviewServer,
      "/projects/project_a",
    );
    const composer = await screen.findByRole("form", {
      name: "What do you want to check?",
    });
    const suggestion = await within(composer).findByRole("link", {
      name: /OpenAPI · Operation trace/,
    });
    expect(suggestion).toHaveTextContent("Format matches");
    expect(suggestion).toHaveAttribute(
      "href",
      "/checks/new?project=project_a&type=openapi-operation-trace",
    );
    // Active testing needs the live target; a docs input is missing.
    expect(within(composer).queryByRole("link", { name: /WSTG/ })).toBeNull();
    expect(
      within(composer).queryByRole("link", { name: /docs review/ }),
    ).toBeNull();
    expect(
      within(composer).getByRole("link", { name: "Choose check type" }),
    ).toHaveAttribute("href", "/checks/new?project=project_a");
    await user.type(
      screen.getByRole("textbox", { name: "What do you want to check?" }),
      "Can one customer read another's orders?",
    );
    expect(suggestion).toHaveAttribute(
      "href",
      "/checks/new?project=project_a&objective=Can+one+customer+read+another%27s+orders%3F&type=openapi-operation-trace",
    );
    await user.click(screen.getByRole("button", { name: "Start a check" }));
    // The Start page loads lazily before the navigation settles.
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/checks/new"),
    );
    const params = new URLSearchParams(router.state.location.search);
    expect(params.get("project")).toBe("project_a");
    expect(params.get("objective")).toBe(
      "Can one customer read another's orders?",
    );
    expect(requests.every((request) => request.method === "GET")).toBe(true);
  });

  it("mixes checks, possible issues, Runs and materials in the timeline and filters it in the URL", async () => {
    const { router, user } = renderAt(overviewServer, "/projects/project_a");
    const timeline = await screen.findByRole("region", { name: "Timeline" });
    await user.click(within(timeline).getByText("Timeline"));
    await within(timeline).findByRole("link", { name: "Order IDOR" });
    expect(
      within(timeline).getByRole("link", { name: "Order IDOR" }),
    ).toHaveAttribute("href", "/issues/project_a/finding_1");
    expect(
      within(timeline).getByRole("link", { name: "OpenAPI · Operation trace" }),
    ).toHaveAttribute("href", "/projects/project_a/audits/audit_running");
    expect(
      within(timeline).getByRole("link", { name: "sources/shop" }),
    ).toBeVisible();
    // A check's own Runs are told by the check.
    expect(
      within(timeline).getAllByRole("link", { name: "openapi-from-source@1" }),
    ).toHaveLength(2);
    // A succeeded Run opens its published primary result, and only that.
    expect(
      await within(timeline).findByRole("link", { name: "openapi" }),
    ).toHaveAttribute(
      "href",
      "/runs/run_ok/artifacts/outputs/openapi?revision=r1",
    );
    expect(within(timeline).getAllByText(/Primary result/)).toHaveLength(1);
    expect(within(timeline).getByText("Project created")).toBeVisible();
    await user.click(within(timeline).getByRole("checkbox", { name: "All" }));
    await user.click(
      within(timeline).getByRole("checkbox", {
        name: "Possible issues",
      }),
    );
    expect(router.state.location.search).toBe("?timeline=issues");
    expect(within(timeline).getAllByText("Possible issue found")).toHaveLength(
      3,
    );
    expect(
      within(timeline).queryByRole("link", {
        name: "OpenAPI · Operation trace",
      }),
    ).toBeNull();
    expect(within(timeline).queryByText("Project created")).toBeNull();
  });

  it("shows the primary result of recent Runs and never guesses a missing one", async () => {
    renderAt(overviewServer, "/projects/project_a");
    const results = await screen.findByRole("region", {
      name: "Recent results",
    });
    expect(
      await within(results).findByRole("link", {
        name: "openapi details",
      }),
    ).toHaveAttribute(
      "href",
      "/runs/run_ok/artifacts/outputs/openapi?revision=r1",
    );
    expect(
      await within(results).findByText(/was not produced/),
    ).toHaveTextContent("Primary result openapi was not produced.");
    expect(within(results).getByText(/Run only/)).toBeVisible();
    const runs = screen.getByRole("region", { name: "Recent Runs" });
    expect(within(runs).getAllByText("Succeeded")).toHaveLength(2);
    expect(
      within(runs).getByRole("link", { name: "All Runs" }),
    ).toHaveAttribute("href", "/projects/project_a/runs");
  });

  it.each([
    ["Recent Runs", "Recent Runs", { limit: 5 }],
    ["Recent results", "Successful Runs", { limit: 3, state: "succeeded" }],
  ])(
    "keeps the %s source when opening its producing Run",
    async (region, label, options) => {
      const { user, router } = renderAt(overviewServer, "/projects/project_a");
      const source = await screen.findByRole("region", {
        name: region as string,
      });
      const link = await waitFor(() => {
        const found = within(source)
          .getAllByRole("link")
          .find((node) => node.getAttribute("href") === "/runs/run_ok");
        expect(found).toBeDefined();
        return found!;
      });
      await user.click(link);
      await waitFor(() =>
        expect(router.state.location.pathname).toBe("/runs/run_ok"),
      );
      expect(router.state.location.state).toMatchObject({
        returnTo: "/projects/project_a",
        returnLabel: "Project Overview",
        runSource: { kind: "project", label, projectId: "project_a", options },
      });
      expect(
        await screen.findByRole("region", { name: "Source Runs" }),
      ).toBeVisible();
    },
  );

  it("previews only the selected exact output and requires a new action after its revision changes", async () => {
    const source = "note: selected exact output";
    const outputs = {
      run_ok: {
        openapi: { namespace: "outputs", name: "openapi", revision: "r1" },
      },
    };
    const { user, requests, queryClient } = renderAt(
      {
        ...overviewServer,
        outputs,
        outputRead: (_request, url) => {
          expect(url.searchParams.get("revision")).toBe(
            outputs.run_ok.openapi.revision,
          );
          if (url.pathname.endsWith("/metadata"))
            return json({
              ...material("outputs", "openapi", "application/yaml"),
              artifact: outputs.run_ok.openapi,
              size: source.length,
            });
          return bytes(source, "application/yaml");
        },
      },
      "/projects/project_a",
    );
    const results = await screen.findByRole("region", {
      name: "Recent results",
    });
    const card = await within(results).findByRole("article", {
      name: "openapi",
    });
    expect(within(card).getByTitle("outputs/openapi@r1")).toBeVisible();
    const artifactReads = () =>
      requests.filter(
        (request) =>
          new URL(request.url).pathname.includes("/runs/") &&
          new URL(request.url).pathname.includes("/artifacts/"),
      );
    expect(artifactReads()).toHaveLength(0);
    await user.click(within(card).getByRole("button", { name: "Preview" }));
    await within(card).findByText(source.trim());
    expect(
      artifactReads().map((request) => new URL(request.url).pathname),
    ).toEqual([
      "/v1/runs/run_ok/artifacts/outputs/openapi/metadata",
      "/v1/runs/run_ok/artifacts/outputs/openapi",
    ]);
    outputs.run_ok.openapi = { ...outputs.run_ok.openapi, revision: "r2" };
    await act(async () => {
      await queryClient.invalidateQueries({
        queryKey: queryKeys.runs.detail("run_ok"),
      });
    });
    const updated = await within(results).findByTitle("outputs/openapi@r2");
    expect(updated).toBeVisible();
    expect(artifactReads()).toHaveLength(2);
    const nextCard = within(results).getByRole("article", { name: "openapi" });
    expect(
      within(nextCard).getByRole("button", { name: "Preview" }),
    ).toBeVisible();
    await user.click(within(nextCard).getByRole("button", { name: "Preview" }));
    await within(nextCard).findByText(source.trim());
    expect(artifactReads()).toHaveLength(4);
  });

  it("keeps outputs unclassified when roles fail and allows exact metadata retry", async () => {
    let failed = true;
    const source = "paths: {}";
    const { user, requests } = renderAt(
      {
        ...overviewServer,
        workflowUnavailable: true,
        outputRead: (_request, url) => {
          if (url.pathname.endsWith("/metadata"))
            return failed
              ? failure(403, "forbidden", "Output access denied")
              : json({
                  ...material("outputs", "openapi", "application/yaml"),
                  artifact: {
                    namespace: "outputs",
                    name: "openapi",
                    revision: "r1",
                  },
                  size: source.length,
                });
          return bytes(source, "application/yaml");
        },
      },
      "/projects/project_a",
    );
    const results = await screen.findByRole("region", {
      name: "Recent results",
    });
    const card = await within(results).findByRole("article", {
      name: "openapi",
    });
    await within(results).findAllByText(/Result labels could not be loaded/);
    expect(within(card).getByText("Saved result")).toBeVisible();
    expect(within(card).queryByText("Primary result")).toBeNull();
    await user.click(within(card).getByRole("button", { name: "Preview" }));
    await within(card).findByText("Output access denied");
    expect(reads(requests, "/v1/runs/run_ok/artifacts/outputs/openapi")).toBe(
      0,
    );
    failed = false;
    await user.click(within(card).getByRole("button", { name: "Try again" }));
    await within(card).findByText(source);
    expect(reads(requests, "/v1/runs/run_ok/artifacts/outputs/openapi")).toBe(
      1,
    );
  });

  it("keeps API format discovery when the priority sample contains only source archives", async () => {
    const { requests } = renderAt(
      {
        ...overviewServer,
        artifacts: [
          ...Array.from({ length: 12 }, (_, index) =>
            material("sources", `code-${index}`, "application/zip"),
          ),
          material("openapi", "additional-api", "application/yaml"),
        ],
      },
      "/projects/project_a",
    );
    const glance = await screen.findByRole("region", { name: "At a glance" });
    await within(glance).findByText("Source code, API spec");
    const materialReads = requests.filter(
      (request) =>
        new URL(request.url).pathname === "/v1/projects/project_a/artifacts",
    );
    expect(materialReads).toHaveLength(3);
    expect(
      materialReads.every(
        (request) =>
          Number(new URL(request.url).searchParams.get("limit")) <= 5,
      ),
    ).toBe(true);
  });

  it("offers the materials and the live target as chips", async () => {
    const { requests } = renderAt(overviewServer, "/projects/project_a");
    const chips = await screen.findByRole("region", {
      name: "Project materials",
    });
    expect(
      await within(chips).findByRole("link", { name: /Source code/ }),
    ).toHaveAttribute(
      "href",
      "/projects/project_a/artifacts/sources/shop?revision=shop-r1",
    );
    expect(
      within(chips).getByRole("link", { name: /API spec/ }),
    ).toHaveAttribute(
      "href",
      "/projects/project_a/artifacts/openapi/shop-api?revision=shop-api-r1",
    );
    expect(
      within(chips).getByRole("link", { name: "Add a live target" }),
    ).toHaveAttribute("href", "/projects/project_a/settings#live-target");
    expect(
      within(chips).getByRole("link", { name: "Add material" }),
    ).toHaveAttribute("href", "/projects/project_a/artifacts?add=artifact");
    const materialReads = requests.filter(
      (r) => new URL(r.url).pathname === "/v1/projects/project_a/artifacts",
    );
    expect(materialReads).toHaveLength(3);
    expect(new URL(materialReads[0]!.url).searchParams.get("order")).toBe(
      "material",
    );
    expect(new URL(materialReads[0]!.url).searchParams.get("limit")).toBe("5");
  });
  it("keeps the possible-issue count while a running check's revision advances", async () => {
    const server: FakeServer = {
      ...overviewServer,
      audits: { project_a: [...overviewServer.audits!.project_a!] },
      findings: { ...overviewServer.findings },
    };
    const { requests, user } = renderAt(server, "/projects/project_a");
    const glance = await screen.findByRole("region", { name: "At a glance" });
    await within(glance).findByRole("link", { name: "3 to review" });
    // The running check moves on: a new revision with one more possible
    // issue, whose read takes a while.
    server.audits!.project_a![0] = {
      ...server.audits!.project_a![0]!,
      revision: 2,
    };
    server.findings!.audit_running = [
      finding("project_a", "finding_1", "Order IDOR"),
      finding("project_a", "finding_9", "Price tampering"),
    ];
    const held = deferred();
    server.holdFindings = (auditId) =>
      auditId === "audit_running" ? held.promise : undefined;
    const issueReads = () => reads(requests, "/v1/projects/project_a/findings");
    const before = issueReads();
    await user.click(
      screen.getByRole("button", { name: "Refresh project details" }),
    );
    await waitFor(() => expect(issueReads()).toBe(before + 1));
    // The previous revision stays counted while the new one loads.
    expect(
      within(glance).getByRole("link", { name: "3 to review" }),
    ).toBeVisible();
    expect(within(glance).queryByText("Counting…")).toBeNull();
    act(() => held.resolve());
    expect(
      await within(glance).findByRole("link", { name: "4 to review" }),
    ).toBeVisible();
  });

  it("counts only running checks as running and names stopping and finishing ones", async () => {
    renderAt(
      {
        projects: [projectA],
        audits: {
          project_a: [
            check("project_a", "audit_running", "active"),
            check("project_a", "audit_stopping", "cancelling"),
            check("project_a", "audit_finishing", "finalizing"),
          ],
        },
      },
      "/projects/project_a",
    );
    const glance = await screen.findByRole("region", { name: "At a glance" });
    expect(
      await within(glance).findByRole("link", { name: "1 running" }),
    ).toBeVisible();
    expect(within(glance).getByText("1 finishing · 1 stopping")).toBeVisible();
  });

  it("shows a check paused on the Checks tab when the overview opens again", async () => {
    const checks = [...overviewServer.audits!.project_a!];
    const server: FakeServer = {
      ...overviewServer,
      audits: { project_a: checks },
      mutateAudit: (auditId, action) => {
        const index = checks.findIndex((audit) => audit.auditId === auditId);
        const audit = checks[index];
        if (audit === undefined || action !== "pause")
          throw new Error(`unexpected ${action} of ${auditId}`);
        const paused: Audit = {
          ...audit,
          state: "paused",
          revision: audit.revision + 1,
        };
        checks[index] = paused;
        return json(paused, 200, { ETag: `"${paused.revision}"` });
      },
    };
    const { user } = renderAt(server, "/projects/project_a");
    const glance = await screen.findByRole("region", { name: "At a glance" });
    expect(
      await within(glance).findByRole("link", { name: "1 running" }),
    ).toBeVisible();
    const sections = screen.getByRole("navigation", {
      name: "Project sections",
    });
    await user.click(within(sections).getByRole("link", { name: "Checks" }));
    // The section loads lazily, and the overview's timeline links the same
    // check by the same name: look for its row once the overview has left.
    await waitFor(() =>
      expect(screen.queryByRole("region", { name: "At a glance" })).toBeNull(),
    );
    const row = (
      await screen.findByRole("link", { name: "OpenAPI · Operation trace" })
    ).closest("li")!;
    await user.click(
      within(row).getByRole("button", { name: "Pause new Audit Runs" }),
    );
    expect(await within(row).findByText("Paused")).toBeVisible();
    // Back within the overview's polling interval: the pause refreshed the
    // check page the overview reads, so it does not show the old state.
    await user.click(within(sections).getByRole("link", { name: "Overview" }));
    const after = await screen.findByRole("region", { name: "At a glance" });
    expect(await within(after).findByText("None running")).toBeVisible();
    expect(within(after).queryByRole("link", { name: "1 running" })).toBeNull();
  });

  it("stops listing a check deleted elsewhere once its page finds it gone", async () => {
    const checks = [...overviewServer.audits!.project_a!];
    const { router, user } = renderAt(
      { ...overviewServer, audits: { project_a: checks } },
      "/projects/project_a",
    );
    const glance = await screen.findByRole("region", { name: "At a glance" });
    expect(
      await within(glance).findByRole("link", { name: "1 running" }),
    ).toBeVisible();
    const timeline = screen.getByRole("region", { name: "Timeline" });
    const link = await within(timeline).findByRole("link", {
      name: "OpenAPI · Operation trace",
    });
    // The running check is deleted in another tab; the overview still lists
    // it and links to it.
    checks.splice(
      checks.findIndex((audit) => audit.auditId === "audit_running"),
      1,
    );
    await user.click(link);
    // The check page answers 404 and returns to the project's checks.
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/projects/project_a/audits"),
    );
    const sections = await screen.findByRole("navigation", {
      name: "Project sections",
    });
    // Back within the overview's polling interval: the 404 refreshed the
    // check page the overview reads, so it neither counts nor links the
    // deleted check.
    await user.click(within(sections).getByRole("link", { name: "Overview" }));
    const after = await screen.findByRole("region", { name: "At a glance" });
    expect(await within(after).findByText("None running")).toBeVisible();
    expect(within(after).queryByRole("link", { name: "1 running" })).toBeNull();
    // Its possible issue ("Order IDOR") is no longer counted either.
    expect(
      await within(after).findByRole("link", { name: "3 to review" }),
    ).toBeVisible();
    expect(
      within(screen.getByRole("region", { name: "Timeline" })).queryByRole(
        "link",
        { name: "OpenAPI · Operation trace" },
      ),
    ).toBeNull();
  });
});

describe("Project settings", () => {
  it("keeps internals behind Technical details and offers deletion in a danger zone", async () => {
    const { user } = renderAt(
      { projects: [projectA] },
      "/projects/project_a/settings",
    );
    await screen.findByRole("region", { name: "Project details" });
    expect(screen.getByRole("region", { name: "Live target" })).toBeVisible();
    await user.click(screen.getByText("Technical details"));
    expect(
      screen.getByRole("link", { name: "Runtime configuration" }),
    ).toHaveAttribute("href", "/operations/configuration");
    expect(screen.getByText("Revision")).toBeVisible();
    await user.click(
      screen.getByRole("button", { name: "Delete this project" }),
    );
    const dialog = screen.getByRole("alertdialog", {
      name: "Delete Project A?",
    });
    expect(
      within(dialog).getByRole("button", { name: "Delete Project" }),
    ).toBeDisabled();
  });

  it("saves project details without waiting for every cross-project list", async () => {
    let saved = false;
    const server: FakeServer = {
      projects: [projectA, projectB],
      // After the write, no project's checks answer (a slow Server).
      holdAudits: () => saved,
      updateProject: async (request) => {
        saved = true;
        const body = (await request.json()) as {
          name: string;
          description: string;
        };
        const updated = { ...projectA, ...body, revision: "2" };
        server.projects = [updated, projectB];
        return json(updated, 200, { ETag: '"2"' });
      },
    };
    const { user } = renderAt(server, "/projects/project_a/settings");
    await screen.findByRole("region", { name: "Project details" });
    await user.click(screen.getByRole("button", { name: "Edit metadata" }));
    await user.clear(screen.getByLabelText("Name"));
    await user.type(screen.getByLabelText("Name"), "Shop APIs");
    await user.click(screen.getByRole("button", { name: "Save changes" }));
    expect(
      await screen.findByRole("button", { name: "Edit metadata" }),
    ).toBeVisible();
    expect(
      screen.getByRole("heading", { name: "Shop APIs", level: 2 }),
    ).toBeVisible();
  });

  it("shows the runtime configuration link to operators only", async () => {
    const { user } = renderAt(
      { projects: [projectA], capabilities: ["user"] },
      "/projects/project_a/settings",
    );
    await screen.findByRole("region", { name: "Project details" });
    await user.click(screen.getByText("Technical details"));
    expect(
      screen.queryByRole("link", { name: "Runtime configuration" }),
    ).toBeNull();
  });
  it("opens the live target sheet from the overview's Add chip", async () => {
    const { router, user } = renderAt(
      { projects: [projectA] },
      "/projects/project_a",
    );
    const chips = await screen.findByRole("region", {
      name: "Project materials",
    });
    await user.click(
      within(chips).getByRole("link", { name: "Add a live target" }),
    );
    const sheet = await screen.findByRole("dialog", {
      name: "Application access",
    });
    expect(router.state.location.pathname).toBe("/projects/project_a/settings");
    expect(router.state.location.hash).toBe("#live-target");
    // Back and reload show Settings without the sheet.
    await waitFor(() =>
      expect(
        (router.state.location.state as Record<string, unknown> | null)
          ?.openTargetSheet,
      ).toBeUndefined(),
    );
    expect(sheet).toBeVisible();
    await user.click(
      within(sheet).getByRole("button", { name: "Close target dialog" }),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Configure target" }),
      ).toHaveFocus(),
    );
  });

  it("lands on the Live target for settings#live-target", async () => {
    renderAt(
      {
        projects: [
          { ...projectA, httpTarget: { url: "https://shop.example.test" } },
        ],
      },
      "/projects/project_a/settings#live-target",
    );
    const edit = await screen.findByRole("button", { name: "Edit target" });
    await waitFor(() => expect(edit).toHaveFocus());
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("Project Runs", () => {
  it("keeps view, state and cursor in the URL and links a check's Runs to the check", async () => {
    const { requests, user, router } = renderAt(
      {
        projects: [projectA],
        runs: [run("run_item", "succeeded", { "audit.id": "audit_running" })],
      },
      "/projects/project_a/runs?view=completed&state=succeeded",
    );
    const origin = await screen.findByRole("link", {
      name: "Check · _running",
    });
    expect(origin).toHaveAttribute(
      "href",
      "/projects/project_a/audits/audit_running",
    );
    expect(screen.getByRole("button", { name: "Completed" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("combobox", { name: "State" })).toHaveValue(
      "succeeded",
    );
    const read = requests
      .map((request) => new URL(request.url))
      .find((url) => url.pathname === "/v1/projects/project_a/runs");
    expect(read?.searchParams.get("lifecycle")).toBe("terminal");
    expect(read?.searchParams.get("state")).toBe("succeeded");
    expect(read?.searchParams.get("limit")).toBe("25");
    expect(screen.getByText("Identity & labels (1)")).toBeVisible();
    await user.click(
      screen.getByRole("link", { name: "openapi-from-source@1" }),
    );
    await waitFor(() =>
      expect(router.state.location.pathname).toBe("/runs/run_item"),
    );
    expect(router.state.location.state).toMatchObject({
      returnTo: "/projects/project_a/runs?view=completed&state=succeeded",
      runSource: {
        kind: "project",
        label: "Project Runs",
        projectId: "project_a",
        options: { limit: 25, lifecycle: "terminal", state: "succeeded" },
      },
    });
    expect(
      await screen.findByRole("region", { name: "Source Runs" }),
    ).toBeVisible();
  });
});

describe("Evaluation workspaces", () => {
  const evaluation = projectFixture("evaluation_a", {
    kind: "evaluation",
    name: "Regression eval",
  });

  it("retries an incomplete workspace search and finds the second page", async () => {
    const other = projectFixture("evaluation_b", {
      kind: "evaluation",
      name: "Payments",
    });
    let unavailable = true;
    const { user } = renderAt(
      {
        projects: [evaluation, other],
        projectPage: (url) => {
          if (!url.searchParams.has("cursor"))
            return json(page([evaluation], "second"));
          return unavailable
            ? failure(503, "storage_transaction_conflict", "Try later")
            : json(page([other]));
        },
      },
      "/evals/workspaces",
    );
    await screen.findByRole("link", { name: "Regression eval" });
    const search = screen.getByRole("searchbox", { name: "Search workspaces" });
    await user.type(search, "Payments");
    const retry = await screen.findByRole("button", { name: "Try again" });
    expect(screen.queryByText(/No matching workspaces/)).toBeNull();
    unavailable = false;
    await user.click(retry);
    expect(await screen.findByRole("link", { name: "Payments" })).toBeVisible();
    await user.clear(search);
    expect(
      await screen.findByRole("link", { name: "Regression eval" }),
    ).toBeVisible();
    expect(screen.queryByRole("link", { name: "Payments" })).toBeNull();
  });

  it("finds workspaces by name, description or ID and restores browsing on clear", async () => {
    const other = projectFixture("evaluation_b", {
      kind: "evaluation",
      name: "Payments",
      description: "Nightly samples",
    });
    const { user } = renderAt(
      { projects: [evaluation, other] },
      "/evals/workspaces",
    );
    const search = await screen.findByRole("searchbox", {
      name: "Search workspaces",
    });
    await screen.findByRole("link", { name: "Regression eval" });
    for (const term of ["PAYMENTS", "Nightly", "evaluation_b"]) {
      await user.clear(search);
      await user.type(search, term);
      expect(await screen.findByText("1 of 2")).toBeVisible();
      expect(screen.getByRole("link", { name: "Payments" })).toBeVisible();
      expect(
        screen.queryByRole("link", { name: "Regression eval" }),
      ).toBeNull();
    }
    await user.type(search, "_missing");
    expect(await screen.findByText(/No matching workspaces/)).toBeVisible();
    await user.clear(search);
    expect(
      await screen.findByRole("link", { name: "Regression eval" }),
    ).toBeVisible();
  });

  it("keep their list, sections and wording", async () => {
    const { user } = renderAt({ projects: [evaluation] }, "/evals/workspaces");
    expect(
      await screen.findByRole("heading", { name: "Evaluation workspaces" }),
    ).toBeVisible();
    expect(screen.getByRole("button", { name: "New workspace" })).toBeVisible();
    await user.click(
      await screen.findByRole("link", { name: "Regression eval" }),
    );
    expect(
      await screen.findByRole("heading", { name: "Eval Runs" }),
    ).toBeVisible();
    const sections = screen.getByRole("navigation", {
      name: "Project sections",
    });
    expect(
      within(sections)
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual([
      "Experiments",
      "Datasets",
      "Runs",
      "Artifacts",
      "Workspace settings",
    ]);
    expect(screen.getByLabelText("Workspace actions")).toBeVisible();
    expect(screen.getByRole("heading", { name: "Artifacts" })).toBeVisible();
  });
});
