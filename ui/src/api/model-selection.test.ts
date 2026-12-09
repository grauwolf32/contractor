import cases from "../../../api/testdata/model-profile-id-cases.json";
import { describe, expect, it } from "vitest";
import { schemaViolation } from "./contract";
import { compatibleModelSelection } from "./model-selection";

describe("shared model profile ID grammar", () => {
  it.each(cases.valid)("accepts %j", (id) => {
    expect(schemaViolation("ModelProfileId", id)).toBeUndefined();
    expect(
      schemaViolation("ModelSelectionValue", {
        defaultModel: id,
        roles: { summarizer: id },
      }),
    ).toBeUndefined();
  });
  it.each(cases.invalid)("rejects %j", (id) => {
    expect(schemaViolation("ModelProfileId", id)).toBeDefined();
    expect(
      schemaViolation("ModelSelectionValue", {
        defaultModel: "fixture",
        roles: { worker: id },
      }),
    ).toBeDefined();
  });
});

it("requires a separate summary profile only for an explicit override", () => {
  const models = [
    {
      id: "fixture",
      digest: `sha256:${"a".repeat(64)}`,
      upstreamModel: "fixture/model",
      contextWindowTokens: 131072,
      maxOutputTokens: 8192,
      policies: {
        planner: "planner@1",
        worker: "worker@1",
        audit_completion_worker: "audit@1",
      },
    },
  ];
  expect(
    compatibleModelSelection({ defaultModel: "fixture", roles: {} }, models),
  ).toBe(true);
  expect(
    compatibleModelSelection(
      { defaultModel: "fixture", roles: { summarizer: "fixture" } },
      models,
    ),
  ).toBe(false);
});
