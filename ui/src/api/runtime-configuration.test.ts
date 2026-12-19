import { describe, expect, it } from "vitest";

import mcpSelections from "../../../api/testdata/mcp-gateway/selection-and-capability-cases.json";
import mcpCases from "../../../api/testdata/mcp-gateway/connection-and-credential-cases.json";
import summaryCases from "../../../api/testdata/mcp-gateway/read-model-summary-cases.json";
import { schemaLimit, schemaViolation } from "./contract";

import {
  canonicalRunRuntimeConfiguration,
  canonicalStageRuntimeConfiguration,
} from "./runtime-configuration";

const digest = `sha256:${"1".repeat(64)}`;

describe("shared MCP Gateway contracts", () => {
  it("keeps the consumer preview bound aligned with the shared contract", () => {
    expect(
      schemaLimit(
        "WorkflowMCPRequirements",
        "maxItems",
        "properties",
        "consumers",
      ),
    ).toBe(summaryCases.consumerPreviewLimit);
  });
  it.each(summaryCases.cases)("validates safe summary $name", (test) => {
    expect(
      schemaViolation("RuntimeConfigSummary", test.summary) === undefined,
    ).toBe(test.valid);
  });
  for (const test of mcpCases.connections) {
    it(`validates the MCP connection ${test.name}`, () => {
      expect(
        schemaViolation("RuntimeWorkerAuthorPatch", { mcp: test.block }) ===
          undefined,
      ).toBe(test.valid);
      if (test.valid && test.normalized !== null) {
        expect(
          schemaViolation("NormalizedRuntimeMCPConfig", test.normalized),
        ).toBeUndefined();
      }
    });
  }
  for (const test of mcpCases.credentials) {
    it(`validates the MCP credential ${test.name}`, () => {
      expect(
        schemaViolation("CreateRuntimeCredentialRequest", {
          credentialId: "docs-key",
          kind: "mcp-gateway-key@1",
          material: test.material,
        }) === undefined,
      ).toBe(test.valid);
    });
  }
});

function pin(label: string) {
  return {
    label,
    bindingRevision: "1",
    config: { name: label, version: "1", digest },
  };
}

function allocation(
  logicalAgent: string,
  overrides: Partial<{
    agentLabels: ReturnType<typeof pin>[];
    runtimeAdapters: string[];
    origins: Record<string, { layer: string; configs?: unknown[] }>;
  }> = {},
) {
  return {
    logicalAgent,
    agentLabels: [pin("debug")],
    runtimeAdapters: ["caido-graphql@1", "otlp-http@1"],
    origins: {
      caido: { layer: "workflow_execution_config" },
      workerTelemetry: {
        layer: "agent_labels",
        configs: [{ name: "debug", version: "1", digest }],
      },
    },
    status: "pinned" as const,
    ...overrides,
  } as Parameters<
    typeof canonicalStageRuntimeConfiguration
  >[0]["allocations"][number];
}

describe("Runtime configuration invariants", () => {
  it("accepts canonical Run pins and rejects disordered or misplaced labels", () => {
    expect(
      canonicalRunRuntimeConfiguration({
        default: pin("default"),
        labels: [pin("debug"), pin("proxy")],
      }),
    ).toBe(true);
    for (const value of [
      { default: pin("debug"), labels: [] },
      { default: pin("default"), labels: [pin("proxy"), pin("debug")] },
      { default: pin("default"), labels: [pin("debug"), pin("debug")] },
      { default: pin("default"), labels: [pin("default")] },
    ]) {
      expect(canonicalRunRuntimeConfiguration(value)).toBe(false);
    }
  });

  it("accepts a canonical Stage projection and rejects broken invariants", () => {
    expect(
      canonicalStageRuntimeConfiguration({
        allocations: [allocation("planner"), allocation("reviewer")],
      }),
    ).toBe(true);
    for (const allocations of [
      [allocation("reviewer"), allocation("planner")],
      [allocation("reviewer", { agentLabels: [pin("x"), pin("a")] })],
      [allocation("reviewer", { runtimeAdapters: ["z@1", "a@1"] })],
      [
        allocation("reviewer", {
          origins: { caido: { layer: "agent_labels" } },
        }),
      ],
      [
        allocation("reviewer", {
          origins: {
            caido: {
              layer: "workflow_execution_config",
              configs: [{ name: "debug", version: "1", digest }],
            },
          },
        }),
      ],
    ]) {
      expect(canonicalStageRuntimeConfiguration({ allocations })).toBe(false);
    }
  });
});

describe("shared MCP selections and local capabilities", () => {
  for (const test of mcpSelections.selections) {
    it(`validates the exact selection ${test.name}`, () => {
      expect(
        schemaViolation("ToolsetSelection", {
          ref: test.ref,
          tools: test.tools,
        }) === undefined,
      ).toBe(test.valid);
    });
  }
  for (const test of mcpSelections.capabilities) {
    it(`validates the local capability ${test.name}`, () => {
      expect(
        schemaViolation("RuntimeToolsetCapability", test.value) === undefined,
      ).toBe(test.valid);
    });
  }
});
