import { describe, expect, it } from "vitest";
import { finding, findingSummary } from "../../test/builders";
import {
  totals,
  rank,
  narrative,
  count,
  periodFor,
  type Report,
} from "./summary";
import { filterSearch, readFilters } from "./filters";

function row(id: string, project = "project_example"): Report {
  return {
    id,
    name: id,
    project,
    projectName: project,
    date: "2026-10-04T10:00:00Z",
    gaps: 1,
    issues: [],
    incomplete: false,
    loading: false,
  };
}
function issue(id: string, project = "project_example") {
  return findingSummary(finding(project, "finding_" + id));
}
describe("Reports projection", () => {
  it("takes the latest canonical decision per project, without counting suggestions, duplicates or needs evidence as analyst confirmations", () => {
    const a = row("one"),
      b = row("two"),
      c = row("three", "project_two");
    const first = issue("a");
    a.issues = [
      first,
      issue("b"),
      { ...issue("fact"), severitySuggestion: "informational" },
      {
        ...issue("c"),
        state: "duplicate",
        analystVerdict: "duplicate",
        duplicateTargetId: first.findingId,
      },
      {
        ...issue("d"),
        state: "needs-evidence",
        analystVerdict: "needs_evidence",
      },
      { ...issue("e"), state: "proposed", analystVerdict: "reopen" },
    ];
    b.issues = [
      {
        ...first,
        state: "confirmed",
        analystVerdict: "true_positive",
        revision: 2,
        analystSeverity: "low",
      },
      issue("b"),
      {
        ...issue("f"),
        state: "confirmed",
        analystVerdict: "true_positive",
        analystSeverity: null,
      },
    ];
    c.issues = [issue("a", "project_two")];
    const t = totals([b, a, c]);
    expect(t).toMatchObject({
      all: 3,
      projects: 2,
      gaps: 3,
      pending: 3,
      confirmed: 2,
      high: 0,
    });
    expect(t.severity.filter((s) => s.count)).toEqual([
      { label: "Low", count: 1 },
      { label: "Unrated", count: 1 },
    ]);
    expect(rank([b, a, c])[0]!.total.confirmed).toBe(2);
  });
  it("qualifies coverage and issue data independently", () => {
    const a = row("one");
    a.issues = [issue("b")];
    a.incomplete = true;
    const t = totals([a]);
    expect(count(t.confirmed, t)).toBe("—");
    expect(count(t.pending, t, "pending")).toBe("1+");
    expect(count(t.gaps, t, "gaps")).toBe("1");
    expect(narrative(t, rank([a]))).toContain("incomplete");
    const u = totals([{ ...a, gaps: undefined, incomplete: false }]);
    expect(count(u.pending, u, "pending")).toBe("1");
    expect(count(u.gaps, u, "gaps")).toBe("—");
  });
  it("scopes by local calendar day across a year boundary and preserves URL state", () => {
    const date = new Date(2027, 0, 3, 10);
    expect(periodFor(date, 7).since).toEqual(new Date(2026, 11, 28).getTime());
    expect(periodFor(date, null).since).toBeUndefined();
    const s =
      "?status=ready&project=project_a&page=1&days=7&metric=gaps&sort=latest&q=late";
    expect(filterSearch(readFilters(new URLSearchParams(s)))).toBe(s);
    expect(
      filterSearch(
        readFilters(new URLSearchParams("?days=-7&metric=x&sort=test")),
      ),
    ).toBe("");
  });
});
