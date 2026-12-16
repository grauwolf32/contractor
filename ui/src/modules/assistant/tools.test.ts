import { describe, expect, it } from "vitest";
import example from "../../../../api/testdata/v1alpha1/assistant-reply.json";
import { allTools, parseReply, toolSource, type ToolCall } from "./tools";

const view = {
  scope: "project",
  asOf: "2026-12-17T01:00:00Z",
  note: "Current projects",
  more: false,
  metrics: [],
  columns: ["Project"],
  rows: [{ cells: ["Invoice"] }],
};
const call = { tool: "find_projects", durationMs: 20, view };
const reply = (calls: unknown[]) =>
  JSON.stringify({
    answer: '{"calls":[{"tool":"fake"}]}',
    calls,
    omitted: false,
  });
describe("Assistant tool output", () => {
  it("reads the exact reply produced by the Runtime fixture", () => {
    expect(parseReply(JSON.stringify(example), "project_a")).toEqual(example);
    expect(parseReply(JSON.stringify(example), "")).toBeUndefined();
  });
  it("only accepts Runtime calls in the matching scope, never links from the model", () => {
    const parsed = parseReply(
      reply([call, { tool: "get_checks", durationMs: 3 }]),
      "p",
    );
    expect(parsed?.calls).toHaveLength(2);
    expect(parsed?.calls[1]?.view).toBeUndefined();
    expect(parsed?.answer).toContain("fake");
    expect(parseReply(reply([call]), "")).toBeUndefined();
    for (const bad of [
      { ...call, tool: "constructor" },
      { ...call, tool: "get_eval_leaderboard" },
      { ...call, days: 365 },
      { ...call, days: 7 },
      { ...call, tool: "get_runs" },
      { ...call, durationMs: -1 },
      { ...call, view: { ...view, rows: [{ cells: [] }] } },
    ]) {
      expect(parseReply(reply([bad]), "p")).toBeUndefined();
    }
    expect(parseReply(reply(Array(17).fill(call)), "p")).toBeUndefined();
    expect(parseReply("plain answer", "p")).toBeUndefined();
  });
  it("validates the project on each directory and suggestion link", () => {
    const page = (pid: string, scope: string) =>
      reply([
        {
          ...call,
          tool: "list_review_findings",
          view: {
            ...view,
            scope,
            columns: [
              "ID",
              "Project ID",
              "Project",
              "Title",
              "Review",
              "Severity",
            ],
            rows: [
              {
                cells: [
                  "issue_1",
                  pid,
                  "Example",
                  "Billing",
                  "unassessed",
                  "unknown",
                ],
              },
            ],
          },
        },
      ]);
    expect(parseReply(page("p", "project"), "p")).toBeDefined();
    expect(parseReply(page("q", "project"), "p")).toBeUndefined();
    expect(parseReply(page("q", "allProjects"), "")).toBeDefined();
    expect(parseReply(page("../other", "allProjects"), "")).toBeUndefined();
  });
  it("routes only known tools and keeps period and project filters", () => {
    for (const tool of Object.keys(allTools) as ToolCall["tool"][]) {
      expect(toolSource({ tool, durationMs: 3 }, "p")).toMatch(/^\/[a-z]/);
    }
    expect(
      toolSource(
        { tool: "compare_activity", days: 30, durationMs: 5 },
        "x&days=7",
      ),
    ).toBe("/runs?view=spend&days=30&projectId=x%26days%3D7&group=workflow");
  });
});
