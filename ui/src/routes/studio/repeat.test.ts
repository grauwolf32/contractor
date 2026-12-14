import { describe, expect, it } from "vitest";
import fixture from "../../../../api/testdata/workflow-repeat.json";
import { readDraft, renameBlock, at } from "./document";
import { buildGraph } from "./graph";
import { validateDraft } from "./validation";

describe("bounded Workflow repeat", () => {
  it("keeps repeat references when renaming stages, exits and the input", () => {
    let draft = readDraft(fixture.workflow);
    for (const [section, old, name] of [
      ["stages", "check", "inspect"],
      ["stages", "stopped", "done"],
      ["inputs", "source", "initial"],
    ]) {
      draft = renameBlock(draft, ["spec", section!, old!], name!);
    }
    expect(at(draft.value, ["spec", "repeat", "stages", 0])).toBe("inspect");
    expect(at(draft.value, ["spec", "repeat", "onStop"])).toBe("done");
    expect(
      at(draft.value, ["spec", "repeat", "state", "initial", "name"]),
    ).toBe("initial");
    expect(validateDraft(draft).filter((p) => p.severity === "error")).toEqual(
      [],
    );
  });
  it("shows the stop, iteration and exhausted edges from the Server fixture", () => {
    const draft = readDraft(fixture.workflow);
    const graph = buildGraph(draft);
    expect(graph.edges.some((e) => e.label === "repeat · maximum 3")).toBe(
      true,
    );
    expect(graph.edges.some((e) => e.label === "stop: kind = stop")).toBe(true);
    expect(validateDraft(draft).filter((p) => p.severity === "error")).toEqual(
      [],
    );
  });
});
