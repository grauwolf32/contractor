import { test, expect } from "@playwright/test";
import {
  runRuntimeConfiguration,
  runStatus,
  stageAttempt,
} from "../src/test/builders-execution";
import {
  mockAPI,
  fulfillEmpty,
  fulfillJSON,
  fulfillError,
  fulfillResponse,
  fulfillEmptyPageOrNotFound,
} from "./support/mock-api";
import { createMaterialsReviewAPI } from "./support/materials-workspace";

for (const [theme, width] of [
  ["dark", 1440],
  ["light", 760],
  ["black", 390],
] as const) {
  test(`Assistant shares the project draft and accepted response at ${width} in ${theme}`, async ({
    page,
  }, info) => {
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(
      (theme) => localStorage.setItem("contractor.theme", theme),
      theme,
    );
    const api = createMaterialsReviewAPI();
    const post = "/v1/projects/project_shop/runs";
    let runId = "run_assistant";
    const writes: string[] = [];
    const deletes: string[] = [];
    const errors: string[] = [];
    const snapshot = {
      asOf: "2026-12-16T13:02:00Z",
      projects: [{ projectId: "project_shop", name: "Invoice Lab" }],
      moreProjects: false,
      page: { hasMore: false },
    };
    page.on("pageerror", (error) => errors.push(error.message));
    let pending = width === 1440;
    let labels = {},
      parameters = {};
    await mockAPI(page, async (route, req, url) => {
      if (url.pathname === "/v1/runs") {
        const row = {
          runId,
          workflow: "assistant-chat@4",
          projectId: "project_shop",
          labels,
          state: "succeeded",
          deletable: true,
          createdAt: snapshot.asOf,
          updatedAt: snapshot.asOf,
        };
        return fulfillJSON(route, {
          items: writes.length && !deletes.length ? [row] : [],
          page: { hasMore: false },
        });
      }
      if (req.method() === "DELETE" && url.pathname === "/v1/runs/" + runId) {
        deletes.push(runId);
        return fulfillEmpty(route);
      }
      if (req.method() === "POST" && url.pathname === post) {
        const body = req.postDataJSON();
        expect(body.expectedModelSelectionDigest).toBe(
          "sha256:" + "a".repeat(64),
        );
        labels = body.labels;
        parameters = body.parameters;
        writes.push(body.workflow);
        runId = "run_assistant_" + writes.length;
        return fulfillJSON(
          route,
          {
            runId,
            projectId: "project_shop",
            state: "initializing",
            runtimeLabels: [],
            labels,
            runtimeConfiguration: runRuntimeConfiguration(),
          },
          202,
        );
      }
      if (url.pathname === "/v1/runs/" + runId && pending)
        return fulfillJSON(
          route,
          runStatus(runId, {
            projectId: "project_shop",
            workflow: "assistant-chat@4",
            labels,
            parameters,
            state: "pending",
            deletable: false,
          }),
        );
      if (url.pathname === "/v1/runs/" + runId)
        return fulfillJSON(
          route,
          runStatus(runId, {
            projectId: "project_shop",
            labels,
            parameters,
            workflow: "assistant-chat@4",
            attempts: [
              stageAttempt("reply_1", {
                stage: "reply",
                result: {
                  apiVersion: "contractor/v1alpha1",
                  outcome: "succeeded",
                  artifacts: {},
                  summary: JSON.stringify({
                    answer:
                      (writes.length > 1
                        ? "**30-day update**"
                        : "**Weekly update**") +
                      "\n\nThe draft is ready for review.",
                    omitted: false,
                    calls:
                      writes.length === 3
                        ? [
                            {
                              tool: "list_review_hypotheses",
                              durationMs: 14,
                              view: {
                                scope: "project",
                                asOf: snapshot.asOf,
                                note: "Current hypotheses.",
                                more: false,
                                metrics: [],
                                columns: [
                                  "ID",
                                  "Project ID",
                                  "Project",
                                  "Statement",
                                  "Check",
                                  "Revision",
                                ],
                                rows: [
                                  {
                                    cells: [
                                      "hypothesis_1",
                                      "project_shop",
                                      "Invoice Lab",
                                      "Billing cycles align",
                                      "audit_1",
                                      "2",
                                    ],
                                  },
                                ],
                              },
                            },
                            {
                              tool: "suggest_duplicates",
                              durationMs: 10,
                              view: {
                                scope: "project",
                                asOf: snapshot.asOf,
                                note: "No decisions changed.",
                                more: false,
                                metrics: [{ label: "Groups", value: "1" }],
                                columns: [
                                  "Group",
                                  "Project",
                                  "Title",
                                  "Project ID",
                                  "Finding ID",
                                  "Reason",
                                ],
                                rows: [
                                  {
                                    cells: [
                                      "1",
                                      "Invoice Lab",
                                      "Repeated invoice",
                                      "project_shop",
                                      "issue_a",
                                      "Same invoice number",
                                    ],
                                  },
                                  {
                                    cells: [
                                      "1",
                                      "Invoice Lab",
                                      "Invoice repeated",
                                      "project_shop",
                                      "issue_b",
                                      "",
                                    ],
                                  },
                                ],
                              },
                            },
                          ]
                        : [
                            {
                              tool: "prepare_report",
                              durationMs: 37,
                              days: writes.length > 1 ? 30 : 7,
                              view: {
                                asOf: snapshot.asOf,
                                scope: "project",
                                note: "Report inputs only. No draft saved.",
                                more: true,
                                metrics: [
                                  { label: "Completed checks", value: "5" },
                                  { label: "Known USD", value: "28.00" },
                                  { label: "Missing prices", value: "1" },
                                ],
                                columns: [
                                  "Workflow",
                                  "Runs",
                                  "Known USD",
                                  "Prev. runs",
                                  "Prev. USD",
                                  "Price gaps",
                                ],
                                rows: [
                                  {
                                    cells: [
                                      "Document comparison",
                                      "3",
                                      "28.00",
                                      "1",
                                      "0.40",
                                      "1 / 0",
                                    ],
                                  },
                                ],
                              },
                            },
                            {
                              tool: "get_checks",
                              durationMs: 12,
                              days: writes.length > 1 ? 30 : 7,
                            },
                          ],
                  }),
                },
              }),
            ],
          }),
        );
      if (url.pathname === "/v1/run-spend") {
        expect(url.searchParams.get("projectId")).toBe("project_shop");
        const zero = {
          amount: "0",
          count: 0,
          pricedCalls: "0",
          completeAmount: "0",
          partial: 0,
          unavailable: 0,
        };
        const current = {
          ...zero,
          amount: "28",
          count: 7,
          pricedCalls: "7",
          partial: 1,
          completeAmount: "21",
        };
        return fulfillJSON(route, {
          current,
          previous: {
            ...zero,
            amount: "14",
            completeAmount: "14",
            count: 7,
            pricedCalls: "7",
          },
          reported: "28",
          estimated: "0",
          failed: zero,
          selection: current,
          ...snapshot,
          items: [],
          daily: Array.from({ length: 7 }, (_, i) => ({
            day: "2026-12-1" + i,
            count: 1,
            amount: String(i + 1),
            previous: String((i + 1) / 2),
            succeeded: String(i + 1),
            cancelled: "0",
            failed: "0",
          })),
        });
      }
      if (width === 1440 && url.pathname === "/v1/check-efficiency") {
        expect(url.searchParams.get("projectId")).toBe("project_shop");
        const totals = {
          checks: 5,
          amount: "17",
          partial: 0,
          unavailable: 0,
          confirmed: 2,
          contributors: 1,
          reviewed: 3,
          review: 4,
          evidence: 0,
          estimated: 0,
        };
        const type = {
          key: "document-review",
          name: "Document review",
          totals,
          projectName: "",
          state: "",
        };
        return fulfillJSON(route, {
          ...snapshot,
          current: totals,
          previous: { ...totals, checks: 3 },
          types: [type],
          byProject: [],
          items: [type],
          selected: 1,
          unattributed: 0,
        });
      }
      if (width === 1440 && url.pathname === "/v1/review-analytics") {
        expect(url.searchParams.get("projectId")).toBe("project_shop");
        const current = {
          incoming: 7,
          confirmed: 2,
          rejected: 1,
          duplicate: 0,
          timed: 3,
          medianSeconds: 7200,
        };
        return fulfillJSON(route, {
          ...snapshot,
          current,
          previous: current,
          daily: Array.from({ length: 7 }, (_, i) => ({
            date: "2026-12-1" + i,
            incoming: 1,
            reviewed: i % 2,
          })),
          review: 4,
          evidence: 0,
          aged: 0,
          priority: 0,
          cohortOpen: 4,
          ages: [{ key: "week", name: "week", review: 4, evidence: 0 }],
          backlog: [],
          matrix: [],
          selected: 4,
          items: [],
        });
      }
      if (
        ["/v1/check-efficiency", "/v1/review-analytics"].includes(url.pathname)
      )
        return fulfillError(route, 500, "internal_error");
      if (url.pathname.endsWith("/model-selection"))
        return fulfillJSON(route, {
          projectRevision: "1",
          available: true,
          source: "server",
          modelLimits: { local: 1 },
          profiles: { local: { base: ["worker.server"], alternatives: [] } },
          digest: "sha256:" + "a".repeat(64),
        });
      if (url.pathname.startsWith("/v1/projects"))
        return fulfillResponse(
          route,
          await api.fetch(new Request(url, { headers: req.headers() })),
        );
      return fulfillEmptyPageOrNotFound(route);
    });
    const button = (name: string) =>
      page.getByRole("button", { name, exact: true });
    const input = page.getByRole("textbox", { name: "Message Assistant" });
    async function capture(name: string) {
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth - innerWidth,
        ),
      ).toBeLessThanOrEqual(1);
      await page.screenshot({ path: info.outputPath(name + ".png") });
    }
    await page.goto("/assistant");
    await expect(page.getByText("What can I help with?")).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Review summary/ }),
    ).toBeVisible();
    await capture("new");
    await button("Assistant tools").click();
    await expect(
      page.getByRole("button", { name: /^Materials Choose/ }),
    ).toBeDisabled();
    await expect(
      page.getByRole("button", { name: /^Evals Compare/ }),
    ).toBeEnabled();
    await button("30 days").click();
    await capture("tools");
    await button("Close dialog").click();
    await page.goto("/projects/project_shop/artifacts");
    await button("Ask Assistant").click();
    await expect(page.getByText("Ask about Invoice Lab")).toBeVisible();
    await expect(button("Review summary")).toBeVisible();
    await input.fill("Draft a weekly update");
    await expect(button("Send message")).toBeEnabled();
    await capture("drawer");
    await button("Delete chat").click();
    await expect(page.getByRole("alertdialog")).toContainText(
      "discard the draft",
    );
    await button("Cancel").click();
    await expect(input).toHaveValue("Draft a weekly update");
    expect(deletes).toEqual([]);
    if (pending) {
      await button("Send message").click();
      await expect(page.getByText("pending", { exact: true })).toBeVisible();
      await input.fill("Follow-up");
      pending = false;
    }
    await button("Expand Assistant").click();
    await expect(input).toHaveValue(
      width === 1440 ? "Follow-up" : "Draft a weekly update",
    );
    if (width !== 1440) await button("Send message").click();
    await expect(
      page.getByText("The draft is ready for review."),
    ).toBeVisible();
    expect(writes).toEqual(["assistant-chat@4"]);
    expect(parameters).toMatchObject({
      scope: "Invoice Lab",
      question: "Draft a weekly update",
    });
    const sentContext = page.getByText(
      "Context sent with your question · 7 days",
    );
    await expect(sentContext).toBeVisible();
    await expect(page.getByText("Partial data")).toBeHidden();
    await capture("tool-reply");
    await sentContext.click();
    await expect(page.getByText("Partial data")).toBeVisible();
    await expect(page.getByText(/Cost unavailable unavailable/)).toHaveCount(0);
    if (width === 1440) {
      await button("Review").click();
      await expect(page.getByText("Incoming", { exact: true })).toBeVisible();
      await button("Spend").click();
      expect(
        JSON.parse((parameters as { activity: string }).activity),
      ).toMatchObject({
        review: { needsReview: 4 },
        checks: { completed: 5 },
      });
    } else {
      await expect(button("Review")).toBeDisabled();
      await expect(page.getByText(/Some sources unavailable/)).toBeVisible();
    }
    await capture("reply");
    await sentContext.click();
    const activity = page.getByRole("region", { name: "Tool activity" });
    await expect(activity.getByText("Document comparison")).toBeVisible();
    const table = activity.getByRole("region", { name: "Reports data" });
    expect(await table.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
      true,
    );
    await expect(
      activity.getByRole("link", { name: "Open source" }),
    ).toHaveAttribute("href", "/reports?days=7&project=project_shop");
    await activity.getByText("Unavailable").click();
    await expect(activity.getByText(/Values are unknown/)).toBeVisible();
    await capture("calls");
    await button("Start a workflow or check").click();
    await page
      .getByRole("button", { name: /Project overview.*Describe/ })
      .click();
    await expect(page.getByPlaceholder("Search materials")).toBeVisible();
    await expect(page.getByText("sources/invoice-service")).toBeVisible();
    await expect(page.getByRole("dialog")).toHaveCSS("padding", "20px");
    await capture("launch");
    await button("Close dialog").click();
    if (width === 1440) {
      // Reopen the Project conversation from a fresh global Assistant history.
      await page.reload();
      await page
        .getByRole("button", { name: /Conversation.*succeeded/ })
        .click();
      await expect(
        page.getByText("The draft is ready for review."),
      ).toBeVisible();
      await expect(page.getByText("Document comparison")).toBeVisible();
      await expect(
        page.getByRole("link", { name: "Open project" }),
      ).toHaveAttribute("href", "/projects/project_shop?assistant=open");
    }
    if (width === 760) {
      await page.getByRole("link", { name: "Open project" }).click();
      await expect(button("Close Assistant")).toBeVisible();
    }
    await button("Delete chat").click();
    const confirm = page.getByRole("alertdialog");
    await expect(confirm).toContainText("1 message");
    await capture("delete");
    await confirm.getByRole("button", { name: "Delete chat" }).click();
    await expect(confirm).toHaveCount(0);
    await expect(page.getByText("Ask about Invoice Lab")).toBeVisible();
    await expect(input).toHaveValue("");
    expect(deletes).toEqual([runId]);
    await page.goto("/assistant");
    if (width < 980) await button("Chat history").click();
    await expect(
      page
        .getByText("Your conversations will appear here.")
        .filter({ visible: true }),
    ).toBeVisible();
    expect(writes).toHaveLength(1);
    await page.goto("/projects/project_shop/artifacts");
    await button("Ask Assistant").click();
    await button("Assistant tools").click();
    await expect(
      page.getByRole("button", { name: /^Evals Available/ }),
    ).toBeDisabled();
    await button("30 days").click();
    await page.getByRole("button", { name: /^Reports Draft/ }).click();
    await expect(
      page.getByText("The draft is ready for review."),
    ).toBeVisible();
    expect(writes).toEqual(["assistant-chat@4", "assistant-chat@4"]);
    expect(parameters).toEqual({
      scope: "Invoice Lab",
      question: expect.stringMatching(/^Draft a team report.*30 UTC days/),
    });
    expect(await table.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
      true,
    );
    await expect(
      activity.getByRole("link", { name: "Open source" }),
    ).toHaveAttribute("href", "/reports?days=30&project=project_shop");
    expect(labels).toMatchObject({ "assistant.intent": "tools" });
    await capture("drawer-tools");
    await button("Assistant tools").click();
    await page.getByRole("button", { name: /^Find duplicates Ask/ }).click();
    await expect(
      page.getByText("Same invoice number", { exact: false }),
    ).toBeVisible();
    await expect(
      page.getByRole("link", { name: /Proposed original/ }),
    ).toHaveAttribute("href", "/issues/project_shop/issue_a");
    await expect(
      page.getByRole("link", { name: /Possible duplicate/ }),
    ).toHaveAttribute("href", "/issues/project_shop/issue_b");
    await capture("proposals");
    await page.getByText("Hypotheses", { exact: true }).last().click();
    await expect(
      page.getByRole("link", { name: /Billing cycles align/ }),
    ).toHaveAttribute("href", "/checks?check=audit_1");
    await capture("register");
    expect(errors).toEqual([]);
  });
}
