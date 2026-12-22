import { TEST_SHARED_CONFIG, TestPublicAPI } from "../test/shared-config";
import { describe, expect, it, vi } from "vitest";

import fixture from "../../../api/testdata/v1alpha1/runtime-label-set-cases.json";
import type { RuntimeConfig } from "../config/runtime-config";
import { validateRunDraft } from "../run-drafts/validation";
import { PublicAPI } from "./client";
import {
  listAllRuntimeLabels,
  replaceRuntimeAgentPrincipalLabels,
} from "./operations";
import {
  canonicalRunRuntimeConfiguration,
  canonicalRuntimeLabels,
  RUNTIME_LABEL_LIMIT,
} from "./runtime-configuration";
import type { WorkflowResource } from "./workflows";

const runtimeConfig: RuntimeConfig = {
  uiVersion: "0.1.0",
  supportedApiVersions: ["contractor.public.v1"],
  apiBaseUrl: "http://127.0.0.1:8080",
};

const workflow: WorkflowResource = {
  ref: { name: "labels", version: "1" },
  entryStage: "only",
  mcpRequirements: {
    required: false,
    totalConsumers: 0,
    consumers: [],
    truncated: false,
  },
  parameters: {},
  inputs: {},
  outputs: {},
  stages: {},
};

const digest = `sha256:${"1".repeat(64)}`;

function pin(label: string) {
  return {
    label,
    bindingRevision: "1",
    config: { name: "labels", version: "1", digest },
  };
}

// The Runtime label set rule (RCF-R117 to RCF-R120) gives the Server's and
// the Runtime's verdicts on the shared cases in every browser check.
describe("Runtime label sets", () => {
  it("bounds the set as the Server does", () => {
    expect(fixture.maxLabels).toBe(RUNTIME_LABEL_LIMIT);
    expect(fixture.cases.length).toBeGreaterThan(0);
  });

  it.each(fixture.cases)("$name", async (test) => {
    const canonical = "canonical" in test ? test.canonical : undefined;
    expect(canonicalRuntimeLabels(test.labels)).toEqual(
      test.valid ? canonical : undefined,
    );

    // A Run draft names the set in any order and sends its canonical form.
    const draft = validateRunDraft(
      workflow,
      {
        runtimeLabels: test.labels,
        metadataLabels: [],
        parameters: {},
        artifacts: {},
        artifactReviews: {},
      },
      () => undefined,
      TEST_SHARED_CONFIG.limits,
    );
    expect(draft.errors.runtimeLabels === undefined).toBe(test.valid);
    expect(draft.request?.runtimeLabels).toEqual(
      test.valid ? canonical : undefined,
    );

    // A label replacement sends the canonical set or nothing.
    const sent: Request[] = [];
    const api = new PublicAPI(
      runtimeConfig,
      vi.fn(async (input: RequestInfo | URL) => {
        sent.push(input instanceof Request ? input : new Request(input));
        throw new Error("stop after sending");
      }),
    );
    api.csrf.replace("a".repeat(43));
    const replaced = replaceRuntimeAgentPrincipalLabels(
      api,
      "a".repeat(64),
      test.labels,
      "1",
      "labels-key",
    );
    if (test.valid) {
      await expect(replaced).rejects.not.toBeInstanceOf(TypeError);
      expect(sent).toHaveLength(1);
      expect(await sent[0]!.json()).toEqual({ labels: canonical });
    } else {
      await expect(replaced).rejects.toBeInstanceOf(TypeError);
      expect(sent).toHaveLength(0);
    }

    // A returned Run accepts only a set already in canonical order.
    const stored =
      test.valid && JSON.stringify(test.labels) === JSON.stringify(canonical);
    expect(
      canonicalRunRuntimeConfiguration({
        default: pin("default"),
        labels: test.labels.map(pin),
      }),
    ).toBe(stored);
  });
});

it("collects all 201 safe connection summaries without fetching documents", async () => {
  const requests: string[] = [];
  const api = new TestPublicAPI(
    runtimeConfig,
    vi.fn(async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      const url = new URL(request.url);
      requests.push(url.pathname);
      expect(url.pathname).toBe("/v1/operations/runtime-labels");
      const offset = Number(url.searchParams.get("cursor") ?? "0");
      const next = Math.min(offset + 50, 201);
      const items = Array.from({ length: next - offset }, (_, i) => ({
        label: `docs-${String(offset + i).padStart(3, "0")}`,
        config: { name: "docs", version: "1", digest },
        revision: "1",
        createdBy: "user-1",
        updatedBy: "user-1",
        createdAt: "2026-12-19T00:00:00Z",
        updatedAt: "2026-12-19T00:00:00Z",
        summary: {
          mcp: { state: "configured", valueDigest: digest },
          otherSections: [],
        },
      }));
      return new Response(
        JSON.stringify({
          items,
          page:
            next < 201
              ? { hasMore: true, nextCursor: String(next) }
              : { hasMore: false },
        }),
        {
          status: 200,
          headers: {
            "content-type": "application/json",
            "X-Contractor-API-Version": "contractor.public.v1",
          },
        },
      );
    }),
  );
  const page = await listAllRuntimeLabels(api);
  expect(page.items).toHaveLength(201);
  expect(page.items[200]?.label).toBe("docs-200");
  expect(requests).toHaveLength(5);
});

it("propagates cancellation through the last Runtime label page", async () => {
  const controller = new AbortController();
  const cause = new Error("picker closed");
  let pages = 0;
  let cancelled = false;
  const api = new TestPublicAPI(
    runtimeConfig,
    vi.fn(async (input) => {
      const request = input instanceof Request ? input : new Request(input);
      pages++;
      if (pages === 2) {
        request.signal.addEventListener("abort", () => {
          cancelled = true;
        });
        controller.abort(cause);
      }
      return new Response(
        JSON.stringify({
          items: [],
          page:
            pages === 1
              ? { hasMore: true, nextCursor: "next" }
              : { hasMore: false },
        }),
        {
          headers: {
            "content-type": "application/json",
            "X-Contractor-API-Version": "contractor.public.v1",
          },
        },
      );
    }),
  );
  await expect(
    listAllRuntimeLabels(api, { signal: controller.signal }),
  ).rejects.toBe(cause);
  expect(pages).toBe(2);
  expect(cancelled).toBe(true);
});
