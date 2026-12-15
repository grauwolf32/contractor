import { ARTIFACT_STORAGE_TIMESTAMPS } from "../test/builders";
import { describe, expect, it, vi } from "vitest";
import { runStatus } from "../test/builders-execution";

import type { RuntimeConfig } from "../config/runtime-config";
import { TestPublicAPI as PublicAPI } from "../test/shared-config";
import { schemaLimit } from "./contract";
import {
  CANCELLATION_REASON_BYTES,
  cancelRun,
  deleteRun,
  downloadRunArtifact,
  getRun,
  getRunRepeatDraft,
  getRunArtifactLineage,
  getRunArtifactMetadata,
  listRunArtifacts,
  listRunArtifactVersions,
  listRuns,
} from "./runs";

const runtimeConfig: RuntimeConfig = {
  uiVersion: "0.1.0",
  supportedApiVersions: ["contractor.public.v1"],
  apiBaseUrl: "http://127.0.0.1:8080",
};

function response(
  value: unknown,
  status = 200,
  headers: Record<string, string> = {},
): Response {
  return new Response(
    typeof value === "string" ? value : JSON.stringify(value),
    {
      status,
      headers: {
        "content-type": "application/json",
        "X-Contractor-API-Version": "contractor.public.v1",
        ...headers,
      },
    },
  );
}

describe("Run API", () => {
  it.each([
    {
      label: "empty object",
      config: { variant: "base", agents: {} },
      valid: true,
    },
    { label: "missing", config: { variant: "base" }, valid: false },
    { label: "null", config: { variant: "base", agents: null }, valid: false },
    { label: "array", config: { variant: "base", agents: [] }, valid: false },
  ])(
    "validates operation attempt agents: $label",
    async ({ config, valid }) => {
      const payload = {
        ...runStatus("run-operation"),
        attempts: [
          {
            stageExecutionId: "stage-operation",
            stage: "publish",
            attempt: 1,
            executionConfig: config,
            state: "succeeded",
          },
        ],
      };
      const api = new PublicAPI(
        runtimeConfig,
        vi.fn(async () => response(payload)),
      );
      const result = getRun(api, "run-operation");
      if (valid)
        await expect(result).resolves.toMatchObject({
          attempts: [{ executionConfig: { agents: {} } }],
        });
      else
        await expect(result).rejects.toMatchObject({
          code: "invalid_api_response",
        });
    },
  );

  it.each([
    { origin: { layer: "workflow_execution_config" }, readable: true },
    {
      origin: { layer: "workflow_execution_config", token: "never-cache-this" },
      readable: false,
    },
    { origin: { layer: "unknown-layer" }, readable: false },
    { origin: { layer: "run_execution_config" }, readable: false },
    {
      origin: { layer: "agent_labels" },
      readable: false,
    },
  ])(
    "reads a Run only with valid optional Caido provenance: $readable",
    async ({ origin, readable }) => {
      const pinned = {
        default: {
          label: "default",
          bindingRevision: "1",
          config: {
            name: "local",
            version: "1",
            digest: `sha256:${"0".repeat(64)}`,
          },
        },
        labels: [],
      };
      const output = { namespace: "outputs", name: "report", revision: "r1" };
      const api = new PublicAPI(
        runtimeConfig,
        vi.fn(async () =>
          response({
            runId: "run-1",
            workflow: "analysis@1",
            state: "succeeded",
            deletable: true,
            runtimeLabels: [],
            labels: {},
            runtimeConfiguration: pinned,
            attempts: [
              {
                stageExecutionId: "stage-1",
                stage: "analysis",
                attempt: 1,
                executionConfig: { variant: "base", agents: { analyst: {} } },
                state: "succeeded",
                runtimeConfiguration: {
                  allocations: [
                    {
                      logicalAgent: "analyst",
                      agentLabels: [],
                      runtimeAdapters: ["caido-graphql@1"],
                      origins: { caido: origin },
                      status: "released",
                    },
                  ],
                },
              },
            ],
            transitions: [],
            outputs: { report: output },
            outputPublications: [],
          }),
        ),
      );
      if (!readable) {
        // A schema or layer violation fails the read; nothing is cached.
        await expect(getRun(api, "run-1")).rejects.toMatchObject({
          code: "invalid_api_response",
          status: 200,
        });
        return;
      }
      const run = await getRun(api, "run-1");
      expect(run.state).toBe("succeeded");
      expect(run.outputs.report).toEqual(output);
      expect(run.runtimeConfiguration).toEqual(pinned);
      expect(
        run.attempts[0]?.runtimeConfiguration?.allocations[0]?.origins.caido,
      ).toEqual(origin);
    },
  );

  it("uses exact list/detail and RunScope Artifact query paths", async () => {
    const requests: Request[] = [];
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async (input) => {
        const request = input instanceof Request ? input : new Request(input);
        requests.push(request);
        const path = new URL(request.url).pathname;
        if (path === "/v1/runs") {
          return response({ items: [], page: { hasMore: false } });
        }
        if (path === "/v1/runs/run-1") {
          return response({
            runId: "run-1",
            workflow: "workflow@1",
            state: "running",
            deletable: false,
            runtimeLabels: [],
            labels: {},
            runtimeConfiguration: {
              default: {
                label: "default",
                bindingRevision: "1",
                config: {
                  name: "contractor-empty",
                  version: "1",
                  digest: `sha256:${"0".repeat(64)}`,
                },
              },
              labels: [],
            },
            attempts: [],
            transitions: [],
            outputs: {},
            outputPublications: [],
          });
        }
        if (path === "/v1/runs/run-1/artifacts") {
          return response({ items: [], page: { hasMore: false } });
        }
        if (path.endsWith("/metadata")) {
          return response({
            canUploadNewVersion: false,
            storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
            artifact: {
              namespace: "builder",
              name: "openapi",
              revision: "r1",
            },
            mediaType: "application/yaml",
            size: 2,
            current: true,
            frozen: true,
            createdAt: "2026-08-31T12:00:00Z",
          });
        }
        if (path.endsWith("/versions")) {
          return response({ items: [], page: { hasMore: false } });
        }
        if (path.endsWith("/lineage")) {
          return response({ items: [], page: { hasMore: false } });
        }
        throw new Error(`unexpected ${request.url}`);
      }),
    );

    await listRuns(api, {
      state: "failed",
      lifecycle: "terminal",
      cursor: "run-next",
      labelSelectors: [
        { key: "purpose", value: "eval" },
        { key: "eval.id", value: "eval_01=a" },
      ],
    });
    await getRun(api, "run-1");
    await listRunArtifacts(api, {
      runId: "run-1",
      namespace: "builder",
      cursor: "artifact-next",
    });
    await getRunArtifactMetadata(api, {
      runId: "run-1",
      namespace: "builder",
      name: "openapi",
      revision: "r1",
    });
    await listRunArtifactVersions(api, {
      runId: "run-1",
      namespace: "builder",
      name: "openapi",
      cursor: "version-next",
    });
    await getRunArtifactLineage(api, {
      runId: "run-1",
      namespace: "builder",
      name: "openapi",
      revision: "r1",
      cursor: "lineage-next",
    });

    const runQuery = new URL(requests[0]?.url ?? "http://invalid").searchParams;
    expect(runQuery.get("limit")).toBe("50");
    expect(runQuery.get("scope")).toBe("eval");
    expect(runQuery.get("state")).toBe("failed");
    expect(runQuery.get("lifecycle")).toBe("terminal");
    expect(runQuery.get("cursor")).toBe("run-next");
    expect(runQuery.getAll("label")).toEqual([
      "eval.id=eval_01=a",
      "purpose=eval",
    ]);
    expect(requests[1]?.url).toBe("http://127.0.0.1:8080/v1/runs/run-1");
    expect(new URL(requests[2]?.url ?? "http://invalid").searchParams).toEqual(
      new URLSearchParams({
        limit: "50",
        namespace: "builder",
        cursor: "artifact-next",
      }),
    );
    expect(requests[3]?.url).toContain("revision=r1");
    expect(requests[4]?.url).toContain("cursor=version-next");
    expect(requests[5]?.url).toContain("cursor=lineage-next");
    await listRuns(api);
    expect(new URL(requests[6]!.url).searchParams.get("scope")).toBe("project");
    await listRuns(api, { scope: "all", lifecycle: "terminal" });
    expect(new URL(requests[7]!.url).searchParams.has("scope")).toBe(false);
    await listRuns(api, { scope: "eval", lifecycle: "terminal" });
    const evalQuery = new URL(requests[8]!.url).searchParams;
    expect(evalQuery.get("scope")).toBe("eval");
    expect(evalQuery.has("label")).toBe(false);
  });

  it("rejects a RunScope Artifact page without continuation", async () => {
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async () => response({ items: [] })),
    );
    await expect(
      listRunArtifacts(api, { runId: "run-1" }),
    ).rejects.toMatchObject({ code: "invalid_api_response", status: 200 });
  });

  it("cancels with trimmed reason and accepts only authoritative 200/202", async () => {
    let captured: Request | undefined;
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async (input) => {
        captured = input instanceof Request ? input : new Request(input);
        return response({ runId: "run-1", state: "cancelling" }, 202);
      }),
    );
    api.csrf.replace("a".repeat(43));
    await expect(cancelRun(api, "run-1", "  stop safely  ")).resolves.toEqual({
      runId: "run-1",
      state: "cancelling",
    });
    expect(captured?.headers.get("X-CSRF-Token")).toBe("a".repeat(43));
    await expect(captured?.clone().json()).resolves.toEqual({
      reason: "stop safely",
    });
    await expect(cancelRun(api, "run-1", "   ")).rejects.toThrow(
      "Cancellation reason",
    );
  });

  it("limits the cancellation reason as the Server does, in UTF-8 bytes", async () => {
    const limit = schemaLimit(
      "CancelRunRequest",
      "x-max-utf8-bytes",
      "properties",
      "reason",
    );
    expect(CANCELLATION_REASON_BYTES).toBe(limit);
    const sent = vi.fn();
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async () => {
        sent();
        return response({ runId: "run-1", state: "cancelling" }, 202);
      }),
    );
    api.csrf.replace("a".repeat(43));
    // A four-byte character: exactly the bound is sent, one byte more is not.
    await cancelRun(api, "run-1", "🛑".repeat(limit / 4));
    await expect(
      cancelRun(api, "run-1", `${"🛑".repeat(limit / 4)}x`),
    ).rejects.toThrow(`Cancellation reason must contain 1–${limit} bytes`);
    await expect(
      cancelRun(api, "run-1", "🛑".repeat(limit / 2)),
    ).rejects.toThrow("Cancellation reason");
    expect(sent).toHaveBeenCalledOnce();
  });

  it("deletes a Run through the CSRF-protected bodyless endpoint", async () => {
    let captured: Request | undefined;
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async (input) => {
        captured = input instanceof Request ? input : new Request(input);
        return new Response(null, {
          status: 204,
          headers: {
            "X-Contractor-API-Version": "contractor.public.v1",
          },
        });
      }),
    );
    api.csrf.replace("b".repeat(43));

    await expect(deleteRun(api, "run-1")).resolves.toBeUndefined();
    expect(captured?.method).toBe("DELETE");
    expect(captured?.url).toBe("http://127.0.0.1:8080/v1/runs/run-1");
    expect(captured?.headers.get("X-CSRF-Token")).toBe("b".repeat(43));
    expect(await captured?.clone().text()).toBe("");
  });

  it("downloads one exact RunScope revision through the direct API boundary", async () => {
    let captured: Request | undefined;
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async (input) => {
        captured = input instanceof Request ? input : new Request(input);
        return response("ok", 200, {
          "content-type": "text/plain",
          "content-length": "2",
        });
      }),
    );
    const downloaded = await downloadRunArtifact(api, "run-1", {
      canUploadNewVersion: false,
      storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
      artifact: {
        namespace: "outputs",
        name: "result",
        revision: "r2",
      },
      mediaType: "text/plain",
      size: 2,
      current: true,
      frozen: true,
      createdAt: "2026-08-31T12:00:00Z",
    });
    expect(captured?.url).toBe(
      "http://127.0.0.1:8080/v1/runs/run-1/artifacts/outputs/result?revision=r2",
    );
    expect(await downloaded.blob.text()).toBe("ok");
  });

  it.each(["input_provenance_invalid"])(
    "accepts an ordinary Run blocked by %s without a draft",
    async (code) => {
      const blocked = {
        sourceRunId: "run-1",
        authority: "ordinary",
        workflow: { name: "inspect", version: "1" },
        notices: [
          {
            code,
            severity: "blocking",
            message: "Configure a new Run from the Workflow.",
          },
        ],
      };
      const api = new PublicAPI(
        runtimeConfig,
        vi.fn(async () => response(blocked)),
      );
      await expect(getRunRepeatDraft(api, "run-1")).resolves.toEqual(blocked);
      for (const notices of [
        [],
        [{ ...blocked.notices[0], severity: "warning" }],
      ]) {
        const invalid = new PublicAPI(
          runtimeConfig,
          vi.fn(async () => response({ ...blocked, notices })),
        );
        await expect(getRunRepeatDraft(invalid, "run-1")).rejects.toMatchObject(
          { code: "invalid_api_response" },
        );
      }
    },
  );

  it.each([
    { status: "unavailable" },
    { status: "unavailable", value: {} },
    { status: "available" },
    { status: "available", value: null },
    { status: "available", value: [] },
    { status: "available", value: {} },
  ])(
    "rejects removed executionConfig in a repeat draft: %j",
    async (executionConfig) => {
      const api = new PublicAPI(
        runtimeConfig,
        vi.fn(async () =>
          response({
            sourceRunId: "run-1",
            authority: "ordinary",
            workflow: { name: "inspect", version: "1" },
            notices: [],
            draft: {
              parameters: {},
              runtimeLabels: [],
              labels: {},
              inputs: {},
              executionConfig,
            },
          }),
        ),
      );
      await expect(getRunRepeatDraft(api, "run-1")).rejects.toMatchObject({
        code: "invalid_api_response",
      });
    },
  );

  it("reads and validates the owner-only repeat draft projection", async () => {
    const requests: Request[] = [];
    const exact = {
      namespace: "sources",
      name: "service",
      revision: "source-r1",
    };
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async (input) => {
        const request = input instanceof Request ? input : new Request(input);
        requests.push(request);
        return response({
          sourceRunId: "run-1",
          authority: "ordinary",
          workflow: { name: "inspect", version: "1" },
          notices: [],
          draft: {
            parameters: { objective: "inspect" },
            runtimeLabels: ["debug"],
            labels: {},
            inputs: {
              source: {
                status: "available",
                sourceScope: "user",
                artifact: exact,
                metadata: {
                  canUploadNewVersion: false,
                  storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
                  artifact: exact,
                  mediaType: "application/zip",
                  size: 3,
                  current: false,
                  frozen: false,
                  createdAt: "2026-09-07T10:00:00Z",
                },
              },
            },
          },
        });
      }),
    );

    await expect(getRunRepeatDraft(api, "run-1")).resolves.toMatchObject({
      sourceRunId: "run-1",
      draft: { runtimeLabels: ["debug"] },
    });
    expect(requests[0]?.url).toBe(
      "http://127.0.0.1:8080/v1/runs/run-1/repeat-draft",
    );

    const invalid = new PublicAPI(
      runtimeConfig,
      vi.fn(async () =>
        response({
          sourceRunId: "run-1",
          authority: "ordinary",
          workflow: { name: "inspect", version: "1" },
          notices: [],
          draft: {
            parameters: {},
            runtimeLabels: ["debug", "debug"],
            labels: {},
            inputs: {},
          },
        }),
      ),
    );
    await expect(getRunRepeatDraft(invalid, "run-1")).rejects.toMatchObject({
      code: "invalid_api_response",
    });
  });
});
