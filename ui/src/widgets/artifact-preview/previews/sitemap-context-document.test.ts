import { describe, expect, it } from "vitest";
import shared from "../../../../../api/testdata/project-sitemap-context.json" with { type: "json" };
import maps from "../../../../../api/testdata/project-sitemap-cases.json" with { type: "json" };
import {
  MAXIMUM_PREVIEW_BYTES,
  SITEMAP_CONTEXT_MEDIA_TYPE,
  SITEMAP_MEDIA_TYPE,
} from "../../../api/artifacts";
import { createArtifactPreviewPlan } from "../plan";
import { parseSitemapContext } from "./sitemap-context-document";

const { snapshot, mediaType } = shared;
const { source, selection, inputs, document } = snapshot;
const json = JSON.stringify(snapshot);

describe("Saved sitemap snapshot", () => {
  it("uses only the declared snapshot type, including result files", async () => {
    expect(mediaType).toBe(SITEMAP_CONTEXT_MEDIA_TYPE);
    for (const result of [false, true]) {
      await expect(
        createArtifactPreviewPlan(mediaType, json, result),
      ).resolves.toEqual({
        kind: "sitemap-context",
        summary: {
          revision: source.revision,
          groups: 1,
          members: 0,
          inputs: 1,
        },
      });
    }
    await expect(
      createArtifactPreviewPlan("application/json", json),
    ).resolves.toEqual({ kind: "source" });
    await expect(
      createArtifactPreviewPlan(SITEMAP_MEDIA_TYPE, json),
    ).resolves.toEqual({ kind: "invalid-sitemap" });
    await expect(
      createArtifactPreviewPlan(mediaType, JSON.stringify(document)),
    ).resolves.toEqual({ kind: "invalid-sitemap-context" });
  });

  it("counts saved contents even when only a member was selected", () => {
    const group = maps.observed.groups[0]!;
    const member = group.members[0]!;
    expect(
      parseSitemapContext(
        JSON.stringify({
          ...snapshot,
          selection: { revision: source.revision, members: [member.id] },
          document: maps.observed,
          inputs: [],
        }),
      ),
    ).toEqual({
      revision: source.revision,
      groups: 1,
      members: group.members.length,
      inputs: 0,
    });
  });

  it("bounds the combined selection, separately from the saved counts", () => {
    const group = maps.observed.groups[0]!;
    const groups = Array.from({ length: 100 }, (_, index) => ({
      ...group,
      id: index.toString(16).padStart(64, "0"),
      route: `/example-${index}`,
      members: [],
    }));
    const saved = {
      ...snapshot,
      inputs: [],
    };
    const withGroups = (count: number) =>
      JSON.stringify({
        ...saved,
        document: {
          ...maps.observed,
          groups: [...groups.slice(0, count), group],
        },
        selection: {
          revision: source.revision,
          groups: groups.slice(0, count).map((entry) => entry.id),
          members: [group.members[0]!.id],
        },
      });
    expect(parseSitemapContext(withGroups(99))?.groups).toBe(100);
    expect(parseSitemapContext(withGroups(100))).toBeUndefined();
  });

  it("rejects ambiguous selections or unsupported documents without showing zero counts", async () => {
    const bad = [
      { schema: "project-sitemap-context@2" },
      { extra: true },
      { source: { ...source, name: "different" } },
      { source: { ...source, revision: "changed" } },
      { selection: { revision: source.revision } },
      { selection: { ...selection, members: selection.groups } },
      { selection: { ...selection, groups: ["a".repeat(64)] } },
      {
        selection: {
          ...selection,
          groups: [...selection.groups, ...selection.groups],
        },
      },
      { selection: { ...selection, groups: null } },
      { selection: { ...selection, requireReferencedInputs: "yes" } },
      {
        document: {
          ...document,
          groups: [...document.groups, ...document.groups],
        },
      },
      { document: { ...document, version: "project-sitemap@2" } },
      { inputs: [{ ...inputs[0], digest: "wrong" }] },
      { inputs: [...inputs, ...inputs] },
      {
        inputs: Array.from({ length: 9 }, (_, i) => ({
          ...inputs[0],
          ref: { ...inputs[0]!.ref, name: `file-${i}` },
        })),
      },
    ];
    for (const text of [
      "{",
      "null",
      json.replace('"groups":', '"groups":[],"groups":'),
      ...bad.map((change) => JSON.stringify({ ...snapshot, ...change })),
    ]) {
      await expect(
        createArtifactPreviewPlan(mediaType, text, true),
      ).resolves.toEqual({ kind: "invalid-sitemap-context" });
    }
  });

  it("uses the same preview byte ceiling as the full map", () => {
    expect(
      parseSitemapContext(json.padEnd(MAXIMUM_PREVIEW_BYTES)),
    ).toBeDefined();
    expect(
      parseSitemapContext(json.padEnd(MAXIMUM_PREVIEW_BYTES + 1)),
    ).toBeUndefined();
  });
});
