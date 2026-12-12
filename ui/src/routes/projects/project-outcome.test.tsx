import { screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { audit, workspace } from "../../test/builders";
import { costFixture } from "../../test/llm-cost-fixtures";
import { fakeServer } from "../../test/fake-server";
import { renderWithAPI } from "../../test/render";
import { json, failure } from "../../test/responses";
import { ProjectOutcome } from "./project-outcome";
import {
  checkSpend,
  reviewSummary,
  teamBrief,
} from "../../widgets/check-outcome/summary";

const check = audit("project_one", "audit_one", "completed", { revision: 2 });
const data = workspace(check, {
  totalTasks: 7,
  completedTasks: 7,
  findings: 6,
  needsReviewFindings: 4,
});
const cost = costFixture("audit", check.auditId, {
  basis: "estimated",
  coverage: "partial",
});

describe("Check outcome", () => {
  it("keeps total findings distinct from decisions and gaps distinct from completed work", () => {
    const snapshot = { ...data, completedTasks: 5, gaps: 1, pendingTasks: 1 };
    const text = teamBrief(
      check,
      "Example",
      snapshot,
      checkSpend(cost, false),
      "ready",
    );
    expect(text).toContain("4 issues need a decision");
    expect(text).toContain("5 of 7 tasks · 1 technical gap · 1 pending");
    expect(text).toContain("4 of 6 awaiting review");
    expect(text).toContain("$12.84 · Estimate · Partial");
    expect(text).not.toMatch(/confirmed|assessed|approved/i);
    expect(reviewSummary({ ...snapshot, needsReviewFindings: 0 }).next).toBe(
      "gaps",
    );
  });
  it("keeps missing and unsettled cost separate from a real zero", () => {
    expect(checkSpend(undefined, false)).toBe("Unavailable");
    expect(
      checkSpend(
        { ...cost, amount: null, coverage: "unavailable", pending: true },
        false,
      ),
    ).toBe("Awaiting cost");
    expect(
      checkSpend({ ...cost, coverage: "complete", amount: "0" }, false),
    ).toBe("$0.00 · Estimate");
    expect(
      checkSpend(
        {
          ...cost,
          coverage: "complete",
          amount: "0.0003",
          historicalGap: true,
        },
        false,
      ),
    ).toContain("<$0.01 · Estimate · Partial");
  });
  it("does not imply success for zero work, stopped checks, or unfinished work", () => {
    expect(reviewSummary(workspace(check)).headline).toBe(
      "No tasks were accepted",
    );
    expect(
      reviewSummary({
        ...data,
        executionState: "failed",
        needsReviewFindings: 0,
      }).headline,
    ).toBe("Check failed");
    expect(
      reviewSummary({
        ...data,
        executionState: "paused",
        needsReviewFindings: 0,
      }).headline,
    ).toBe("Check paused");
    expect(
      reviewSummary({
        ...data,
        completedTasks: 5,
        pendingTasks: 2,
        needsReviewFindings: 0,
      }).headline,
    ).toBe("2 tasks still pending");
  });
  it("retries missing and earlier snapshots and only copies the current check", async () => {
    let attempts = 0;
    const server = fakeServer({
      "GET /v1/audits/{auditId}/workspace": () => {
        attempts++;
        if (attempts === 1) return failure(500);
        return json(
          attempts === 2
            ? { ...data, auditRevision: 1, needsReviewFindings: 0 }
            : data,
        );
      },
      "GET /v1/audits/{auditId}/llm-cost": () => json(cost),
    });
    const { user } = renderWithAPI(
      <ProjectOutcome project="Example" checks={[check]} />,
      { server },
    );
    for (let i = 0; i < 2; i++) {
      const retry = await screen.findByRole("button", {
        name: "Retry summary",
      });
      expect(screen.queryByRole("button", { name: "Team brief" })).toBeNull();
      await user.click(retry);
    }
    await user.click(await screen.findByRole("button", { name: "Team brief" }));
    const clipboard = vi.spyOn(navigator.clipboard, "writeText");
    try {
      await user.click(screen.getByRole("button", { name: "Copy brief" }));
      expect(clipboard).toHaveBeenCalledWith(
        expect.stringContaining("4 issues need a decision"),
      );
      expect(clipboard).toHaveBeenCalledWith(
        expect.stringContaining("$12.84 · Estimate · Partial"),
      );
      expect(clipboard).not.toHaveBeenCalledWith(
        expect.stringContaining("Report — Ready"),
      );
      clipboard.mockRejectedValueOnce(new Error("denied"));
      await user.click(screen.getByRole("button", { name: "Copy brief" }));
      expect(await screen.findByText("Copy the brief manually.")).toBeVisible();
    } finally {
      clipboard.mockRestore();
    }
  });
});
