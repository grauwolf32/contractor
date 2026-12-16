import cases from "../../../api/testdata/model-profile-id-cases.json";
import { describe, expect, it } from "vitest";
import { schemaViolation } from "./contract";
import { compatibleModelSelection, MODEL_ROLES } from "./model-selection";

describe("shared model profile ID grammar", () => {
  it("supports all deployment overrides in a single selection", () => {
    expect([...MODEL_ROLES].sort()).toEqual([...cases.selectionRoles].sort());
    expect(
      schemaViolation("ModelSelectionValue", {
        defaultModel: "fixture",
        roles: Object.fromEntries(
          cases.selectionRoles.map((key) => [key, "fixture"]),
        ),
      }),
    ).toBeUndefined();
  });
  it.each(cases.valid)("accepts %j", (id) => {
    expect(schemaViolation("ModelProfileId", id)).toBeUndefined();
    expect(
      schemaViolation("ModelSelectionValue", {
        defaultModel: id,
        roles: { summarizer: id, assistant: id },
      }),
    ).toBeUndefined();
  });
  it.each(cases.invalid)("rejects %j", (id) => {
    expect(schemaViolation("ModelProfileId", id)).toBeDefined();
    for (const role of cases.selectionRoles) {
      expect(
        schemaViolation("ModelSelectionValue", {
          defaultModel: "fixture",
          roles: { [role]: id },
        }),
      ).toBeDefined();
    }
  });
});

it("uses Worker capabilities for Assistant and checks explicit Summarizer overrides independently", () => {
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
  expect(
    compatibleModelSelection(
      { defaultModel: "fixture", roles: { assistant: "fixture" } },
      models,
    ),
  ).toBe(true);
  expect(
    compatibleModelSelection(
      { defaultModel: "fixture", roles: { assistant: "planner-only" } },
      [
        ...models,
        {
          ...models[0]!,
          id: "planner-only",
          policies: { planner: "planner@1" },
        },
      ],
    ),
  ).toBe(false);
});
