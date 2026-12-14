import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { setSelectionField } from "./advanced-edits";
import { at, editDraft, patchDraft, readDraft, starter } from "./document";
import { validateAdvanced } from "./advanced-validation";

const example = (name: string) =>
  readDraft(
    readFileSync(
      "../internal/config/testdata/auxiliary-defaults/" + name + ".yaml",
      "utf8",
    ),
  );
const config = ["spec", "executionConfig"];
const binding = [...config, "stages", "copy", "agents", "builder"];

describe("Workflow model defaults", () => {
  it("omits redundant fields on new workflows and removes only empty ancestors", () => {
    expect(starter("Workflow").source).not.toMatch(
      /(summarizer|compactor)ModelPolicy/,
    );
    const draft = editDraft(example("explicit"), (doc) =>
      setSelectionField(doc, binding, "summarizerModelPolicy", ""),
    );
    expect(at(draft.value, config)).toEqual(
      at(example("inherited").value, config),
    );
    expect(validateAdvanced(draft)).toEqual([]);
  });
  it("keeps an explicit reset and the inherited selection across unrelated edits", () => {
    const draft = patchDraft(example("reset"), ["metadata", "version"], "2");
    const roundtrip = readDraft(draft.source);
    expect(at(roundtrip.value, [...binding, "summarizerModelPolicy"])).toBe(
      "summarizer@1",
    );
    expect(
      at(roundtrip.value, [...config, "workers", "summarizerModelPolicy"]),
    ).toBe("summarizer_fixture_b@1");
    expect(validateAdvanced(roundtrip)).toEqual([]);
    expect(validateAdvanced(patchDraft(roundtrip, binding, {}))).toContainEqual(
      expect.objectContaining({ path: binding, severity: "error" }),
    );
  });
});
