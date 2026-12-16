import { screen, waitFor, within } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import { renderApplication } from "../../test/application";
import {
  runRuntimeConfiguration,
  runStatus,
  stageAttempt,
} from "../../test/builders-execution";
import { artifactMetadata, artifactWrite } from "../../test/builders";
import {
  bytes,
  emptyPageOrNotFound,
  failure,
  json,
  page,
} from "../../test/responses";
import {
  modelPreviewFixture,
  projectFixture,
  draftAudit,
  profileFixture,
  startResponse,
} from "../checks/start/test-fixtures";
import { workflow } from "../../modules/assistant/conversation";

const project = projectFixture();
const source = artifactMetadata("sources", "source");
const note = artifactMetadata("documents", "brief.md", {
  mediaType: "text/markdown",
  size: 5,
});
const digest = modelPreviewFixture().digest;
const preview = {
  ...modelPreviewFixture(),
  source: "server",
  modelLimits: { local: 1 },
  profiles: { local: { base: ["worker.server"], alternatives: [] } },
};
const button = (name: string) => screen.findByRole("button", { name });
function created(projectId?: string) {
  return json(
    {
      runId: "run_chat",
      projectId,
      runtimeConfiguration: runRuntimeConfiguration(),
      runtimeLabels: [],
      labels: {},
      state: "initializing",
    },
    202,
  );
}
function completed(
  parameters: Record<string, string>,
  labels: Record<string, string>,
  projectId?: string,
) {
  return json(
    runStatus("run_chat", {
      workflow,
      parameters,
      labels,
      ...(projectId ? { projectId } : {}),
      attempts: [
        stageAttempt("reply_1", {
          stage: "reply",
          result: {
            apiVersion: "contractor/v1alpha1",
            outcome: "succeeded",
            artifacts: {},
            summary: JSON.stringify({
              answer: "**Accepted answer**",
              calls: [],
              omitted: false,
            }),
          },
        }),
      ],
    }),
  );
}

describe("Assistant", () => {
  it("requests current summaries without loading records or mixing in weekly analytics", async () => {
    let payload = { parameters: {}, labels: {} };
    const requested: string[] = [];
    const { user } = renderApplication("/assistant", {
      server: async (req, url) => {
        // The global Inbox badge reads only the needs_review queue.
        if (
          url.pathname !== "/v1/findings" ||
          url.searchParams.get("verdict") !== "needs_review"
        )
          requested.push(url.pathname);
        if (req.method === "POST" && url.pathname === "/v1/runs") {
          payload = await req.json();
          return created();
        }
        if (url.pathname === "/v1/runs/run_chat")
          return completed(payload.parameters, payload.labels);
        return emptyPageOrNotFound(req, url);
      },
    });
    const action = await screen.findByRole("button", {
      name: /Review summary/,
    });
    await user.click(action);
    expect(await screen.findByText("Accepted answer")).toBeVisible();
    expect(payload).toMatchObject({
      workflow: "assistant-chat@4",
      labels: { "assistant.intent": "review" },
      parameters: {
        scope: "All projects",
        question: expect.stringContaining("hypotheses, facts and findings"),
      },
    });
    expect(payload.parameters).not.toHaveProperty("activity");
    expect(
      requested.filter((path) =>
        /\/(?:review-analytics|findings|hypotheses|run-spend|check-efficiency)$/.test(
          path,
        ),
      ),
    ).toEqual([]);
  });

  it("reuses the exact request on uncertain delivery and uses only the accepted answer", async () => {
    const writes: Request[] = [];
    let payload = { parameters: {}, labels: {} };
    const { user } = renderApplication("/assistant", {
      server: async (req, url) => {
        if (
          [
            "/v1/run-spend",
            "/v1/check-efficiency",
            "/v1/review-analytics",
          ].includes(url.pathname)
        )
          return failure(500);
        if (req.method === "POST" && url.pathname === "/v1/runs") {
          writes.push(req.clone());
          payload = await req.json();
          if (writes.length === 1) return failure(500);
          return created();
        }
        if (url.pathname === "/v1/runs/run_chat")
          return completed(payload.parameters, payload.labels);
        return emptyPageOrNotFound(req, url);
      },
    });
    await user.type(
      await screen.findByLabelText("Message Assistant"),
      "Team status{Enter}",
    );
    await user.click(await button("Retry message"));
    expect(await screen.findByText("Accepted answer")).toBeVisible();
    expect(
      screen.getByText("Activity data was unavailable for this answer."),
    ).toBeVisible();
    expect(writes).toHaveLength(2);
    expect(writes[0]!.headers.get("Idempotency-Key")).toMatch(/^assistant-ui-/);
    expect(writes[1]!.headers.get("Idempotency-Key")).toBe(
      writes[0]!.headers.get("Idempotency-Key"),
    );
    expect(await writes[1]!.json()).toEqual(await writes[0]!.json());
    expect(payload).toMatchObject({
      workflow,
      parameters: { scope: "All projects", question: "Team status" },
    });
  });

  it("pages project files, reads one exact revision, rechecks a changed model and saves only after review", async () => {
    let payload = {
      parameters: { documents: "" },
      labels: {},
      expectedModelSelectionDigest: "",
    };
    let seen = 0;
    const { user, sent } = renderApplication("/assistant", {
      server: async (req, url) => {
        const path = url.pathname;
        if (path === "/v1/projects") return json(page([project]));
        if (path === "/v1/projects/project_shop")
          return json(project, 200, { ETag: '"' + project.revision + '"' });
        if (path.endsWith("/model-selection"))
          return json({
            ...preview,
            digest: seen ? "sha256:" + "b".repeat(64) : digest,
          });
        if (path.endsWith("/artifacts"))
          return url.searchParams.has("cursor")
            ? json(page([note]))
            : json(
                page(
                  Array.from({ length: 50 }, (_, i) =>
                    artifactMetadata("archives", "zip-" + i),
                  ),
                  "cursor2",
                ),
              );
        if (path.endsWith("documents/brief.md"))
          return bytes("Hello", "text/markdown", { ETag: '"r1"' });
        if (path === "/v1/projects/project_shop/runs") {
          payload = await req.json();
          if (++seen === 1) return failure(412, "precondition_failed");
          return created(project.projectId);
        }
        if (path === "/v1/runs/run_chat")
          return completed(
            payload.parameters,
            payload.labels,
            project.projectId,
          );
        if (req.method === "PUT") {
          const file = artifactMetadata("assistant", "update.md", {
            size: (await req.arrayBuffer()).byteLength,
            mediaType: "text/markdown",
          });
          return json(artifactWrite(file), 201, { ETag: '"r1"' });
        }
        return emptyPageOrNotFound(req, url);
      },
    });
    await user.click(await button("Add project material"));
    await user.click(await screen.findByText("Shop service"));
    await user.click(await button("Load more materials"));
    await user.click(await screen.findByText("documents/brief.md"));
    expect(await button("Remove documents/brief.md")).toBeVisible();
    expect(
      new URL(sent("GET", "documents/brief.md")[0]!.url).searchParams.get(
        "revision",
      ),
    ).toBe("r1");
    await user.click(await button("Start a workflow or check"));
    await user.click(await screen.findByText("Architecture model"));
    expect(await button("Start workflow")).toBeVisible();
    expect(screen.getByText("r1")).toBeVisible();
    await user.click(await button("Close dialog"));
    expect(seen).toBe(0);
    await user.type(
      await screen.findByLabelText("Message Assistant"),
      "Summarize{Enter}",
    );
    await user.click(await button("Confirm updated models"));
    expect(seen).toBe(1);
    await user.click(await button("Send message"));
    await user.click(await button("Save to Materials"));
    expect(payload.expectedModelSelectionDigest).toBe(
      "sha256:" + "b".repeat(64),
    );
    expect(JSON.parse(payload.parameters.documents)).toEqual([
      {
        name: "documents/brief.md",
        text: "Hello",
        revision: "r1",
        projectId: "project_shop",
      },
    ]);
    expect(sent("PUT", "")).toHaveLength(0);
    const review = within(screen.getByRole("dialog"));
    const field = review.getByLabelText("File name");
    await user.clear(field);
    await user.type(field, "update.md");
    await user.click(review.getByRole("button", { name: "Save to Materials" }));
    expect(await screen.findByText("Open saved material")).toBeVisible();
    expect(
      sent("PUT", "assistant/update.md")[0]?.headers.get("If-None-Match"),
    ).toBe("*");
  });

  it.each(["workflow", "check"])(
    "reviews the project and revision before starting a %s",
    async (kind) => {
      const check = kind === "check";
      const draft = draftAudit(
        profileFixture("project-discovery", { version: "2" }),
      );
      const writes: Request[] = [];
      const { user } = renderApplication("/assistant", {
        server: (req, url) => {
          const path = url.pathname;
          if (req.method === "POST") {
            writes.push(req.clone());
            if (path.endsWith("/audits"))
              return json(draft, 201, { ETag: '"' + draft.revision + '"' });
            if (path.endsWith("/start")) return json(startResponse(draft));
            return created(project.projectId);
          }
          if (path === "/v1/projects") return json(page([project]));
          if (path.endsWith("/model-selection")) return json(preview);
          if (path.endsWith("/artifacts")) return json(page([source, note]));
          return emptyPageOrNotFound(req, url);
        },
      });
      await user.type(
        await screen.findByLabelText("Message Assistant"),
        check
          ? "Запусти обзор проекта{Enter}"
          : "Create architecture model{Enter}",
      );
      await user.click(await screen.findByText("Shop service"));
      await user.click(
        await screen.findByText(
          check ? "sources/source" : "documents/brief.md",
        ),
      );
      const start = await button(check ? "Start check" : "Start workflow");
      await waitFor(() => expect(start).toBeEnabled());
      expect(writes).toHaveLength(0);
      await user.click(start);
      await waitFor(() => expect(writes).toHaveLength(check ? 2 : 1));
      expect(writes[0]!.headers.get("Idempotency-Key")).toBeTruthy();
      const body = await writes[0]!.json();
      expect(body).toEqual(
        check
          ? {
              expectedModelSelectionDigest: digest,
              profile: { name: "project-discovery", version: "2" },
              inputs: { source: source.artifact },
            }
          : {
              expectedModelSelectionDigest: digest,
              workflow: "likec4-from-materials@2",
              artifacts: { draft: note.artifact },
            },
      );
      if (check)
        expect(writes[1]!.headers.get("If-Match")).toBe(
          '"' + draft.revision + '"',
        );
    },
  );

  it("restores one selected chat without reading unrelated messages and reconciles a stop against a completed Run", async () => {
    const labels = {
      "assistant.ui": "chat",
      "assistant.chat": "chat-ui-" + "c".repeat(32),
      "assistant.intent": "brief",
    };
    const parameters = { question: "Summarize last week" };
    let stopped = false;
    const { user, sent } = renderApplication("/assistant", {
      server: (request, url) => {
        if (url.pathname === "/v1/runs") {
          const row = {
            workflow,
            labels,
            runId: "run_chat",
            state: "running",
            deletable: false,
            createdAt: "2026-12-10T12:15:00Z",
            updatedAt: "2026-12-10T12:15:00Z",
          };
          return json(
            page([row, { ...row, runId: "run_other", workflow: "other@1" }]),
          );
        }
        if (url.pathname === "/v1/runs/run_chat/cancel") {
          stopped = true;
          return json({ runId: "run_chat", state: "succeeded" });
        }
        if (url.pathname === "/v1/runs/run_chat") {
          return stopped
            ? completed(parameters, labels)
            : json(
                runStatus("run_chat", {
                  parameters,
                  labels,
                  workflow,
                  state: "running",
                  deletable: false,
                }),
              );
        }
        return emptyPageOrNotFound(request, url);
      },
    });
    const saved = await screen.findByRole("button", {
      name: /Weekly brief.*running/,
    });
    expect(sent("GET", "/runs/run_chat")).toHaveLength(0);
    await user.click(saved);
    const stop = await button("Stop response");
    expect(await button("Delete chat")).toBeDisabled();
    await user.click(stop);
    expect(await screen.findByText("Accepted answer")).toBeVisible();
    expect(screen.queryByText("Cancelled")).toBeNull();
    expect(sent("GET", "/runs/run_other")).toHaveLength(0);
    expect(sent("POST", "/cancel")).toHaveLength(1);
  });
});
