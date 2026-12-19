import cases from "../../../../api/testdata/project-material-selection.json";
import { expect, it } from "vitest";
import { ARTIFACT_STORAGE_TIMESTAMPS } from "../../test/builders";
import { TEST_SHARED_CONFIG } from "../../test/shared-config";
import {
  artifactOptionKey,
  validateRunDraft,
} from "../../run-drafts/validation";
import { prepareRepeatDraft } from "../../run-drafts/repeat";
import {
  initialRunDraftState,
  RunDraftMemoryStore,
} from "../../run-drafts/memory";
const items = Array.from({ length: 33 }, (_, i) => ({
  artifact: {
    namespace: "docs",
    name: "file-" + Math.max(i, 1),
    revision: "revision-" + i,
  },
  storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
  canUploadNewVersion: true,
  mediaType: "text/plain",
  size: 20,
  current: i !== 0,
  frozen: false,
  createdAt: "2026-09-01T10:00:00Z",
}));
const key = (i: number) => artifactOptionKey(items[i]!.artifact);
it.each(cases)("checks Project selection $name", (c) => {
  const inventory = new Map(
    items.map((m) => [artifactOptionKey(m.artifact), m]),
  );
  if (c.versionless) inventory.delete(key(1));
  const selected = c.members.map((i) => ({ key: key(i), reviewed: true }));
  const request = validateRunDraft(
    {
      ref: { name: "documents", version: "1" },
      entryStage: "read",
      mcpRequirements: {
        required: false,
        totalConsumers: 0,
        consumers: [],
        truncated: false,
      },
      inputs: {
        materials: {
          required: !c.optional,
          materialSet: true,
          mediaTypes: ["text/plain"],
        },
        singleton: { required: false, mediaTypes: ["text/plain"] },
      },
      parameters: {},
      outputs: {},
      stages: {},
    },
    {
      runtimeLabels: [],
      metadataLabels: [],
      parameters: {},
      artifacts: {
        ...(c.dual ? { materials: key(0) } : {}),
        ...(c.singleton ? { singleton: key(32) } : {}),
      },
      artifactReviews: { singleton: key(32) },
      project: true,
      materialSets: {
        materials: selected,
        ...(c.extra ? { [c.extra]: selected } : {}),
      },
    },
    () => inventory,
    TEST_SHARED_CONFIG.limits,
  ).request;
  expect(Boolean(request)).toBe(c.valid);
  if (c.valid) expect(request?.materialSets?.materials).toHaveLength(c.count!);
});
it("retains selected old revisions with separate unconfirmed reviews on repeat", () => {
  const repeat = prepareRepeatDraft({
    sourceRunId: "run-source",
    projectId: "project-one",
    authority: "ordinary",
    notices: [],
    workflow: { name: "docs", version: "1" },
    draft: {
      parameters: {},
      runtimeLabels: [],
      labels: {},
      inputs: {
        docs: {
          status: "available",
          sourceScope: "project",
          members: items.slice(0, 2),
        },
        extra: { status: "available", sourceScope: "project", members: [] },
      },
    },
  });
  expect(repeat?.state.materialSets).toEqual({
    docs: [
      { key: key(0), reviewed: false },
      { key: key(1), reviewed: false },
    ],
    extra: [],
  });
  expect(repeat?.state.knownArtifacts.docs).toEqual(items.slice(0, 2));
});
it("preserves manual members, clearing only a superseded suggestion on refresh", () => {
  const store = new RunDraftMemoryStore("owner");
  const id = {
    workflowName: "docs",
    workflowVersion: "1",
    projectId: "project-one",
  };
  const acquire = (i: number) => {
    const result = store.acquire(
      id,
      initialRunDraftState({ docs: key(i) }, { docs: [items[i]!] }),
    );
    if (result.kind !== "acquired") throw new Error("expected draft");
    return result.entry;
  };
  const entry = acquire(0);
  const next = structuredClone(entry.state);
  next.materialSets.docs = [
    { key: key(0), reviewed: true },
    { key: key(2), reviewed: true },
  ];
  next.artifactSelections = {};
  store.replaceState(entry, next);
  expect(acquire(0).state.materialSets.docs?.[0]?.reviewed).toBe(true);
  expect(acquire(1).state.materialSets.docs).toEqual([
    { key: key(0), reviewed: false },
    { key: key(2), reviewed: true },
  ]);
});
