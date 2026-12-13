import { act, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";

import memberPage from "../../../../api/testdata/evals/valid/member-page.json";
import type { EvalMember } from "../../api/evals";
import { fakeServer } from "../../test/fake-server";
import { renderWithAPI } from "../../test/render";
import { json } from "../../test/responses";
import { MemberExecutions } from "./member";

it("shows a common iteration but omits it for a mixed Task batch", async () => {
  const member = memberPage.items[0] as EvalMember;
  renderWithAPI(<MemberExecutions id="experiment-1" member={member} />, {
    server: fakeServer({
      "GET /v1/eval-experiments/{id}/members/{memberId}/executions": () =>
        json({
          inventoryRevision: 1,
          inventoryComplete: true,
          items: [1, null].map((iteration, index) => ({
            execution: { kind: "run", id: `run-${index}` },
            parent: { kind: "audit", id: "audit-1" },
            workflow: "observe",
            iteration,
            state: "succeeded",
            available: true,
          })),
          gaps: [],
          page: { hasMore: false, nextCursor: null },
        }),
    }),
  });
  const uniform = (
    await screen.findByRole("link", { name: "Run run-0" })
  ).closest("li")!;
  const mixed = screen.getByRole("link", { name: "Run run-1" }).closest("li")!;
  expect(
    within(uniform).getByText("observe · iteration 1 · succeeded"),
  ).toBeVisible();
  expect(within(mixed).getByText("observe · succeeded")).toBeVisible();
  expect(mixed).not.toHaveTextContent(/iteration/);
});

it.each(["blocked", "unsupported", "deleted", "active"] as const)(
  "limits periodic inventory reads for %s",
  async (scenario) => {
    vi.useFakeTimers();
    try {
      const original = memberPage.items[0] as EvalMember;
      const ineligible = scenario === "blocked" || scenario === "unsupported";
      const member: EvalMember = {
        ...original,
        member: {
          ...original.member,
          eligibility: ineligible ? scenario : "eligible",
        },
      };
      let calls = 0;
      const { container } = renderWithAPI(
        <MemberExecutions id="experiment-1" member={member} />,
        {
          server: fakeServer({
            "GET /v1/eval-experiments/{id}/members/{memberId}/executions":
              () => {
                calls++;
                return json({
                  inventoryRevision: 1,
                  inventoryComplete: false,
                  items: ineligible
                    ? []
                    : [
                        {
                          execution: { kind: "audit", id: "audit-member" },
                          parent: null,
                          workflow: null,
                          iteration: null,
                          state: scenario === "deleted" ? "unknown" : "running",
                          available: scenario !== "deleted",
                          ...(scenario === "deleted"
                            ? {}
                            : { projectId: "audit-workspace" }),
                        },
                      ],
                  gaps: ["Incomplete."],
                  page: { hasMore: false, nextCursor: null },
                });
              },
          }),
        },
      );
      await act(async () => await vi.advanceTimersByTimeAsync(60_001));
      if (scenario === "active") {
        expect(calls).toBeGreaterThan(1);
        expect(container.querySelector("a")).toHaveAttribute(
          "href",
          "/projects/audit-workspace/audits/audit-member",
        );
      } else {
        expect(calls).toBe(1);
        expect(container.querySelector("a")).toBeNull();
        await act(async () => {
          screen.getByRole("button", { name: "Refresh executions" }).click();
          await vi.advanceTimersByTimeAsync(20);
        });
        expect(calls).toBe(2);
      }
    } finally {
      vi.useRealTimers();
    }
  },
);
