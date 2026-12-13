import { expect, test } from "@playwright/test";
import {
  mockAPI,
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
} from "./support/mock-api";

for (const width of [320, 390, 840, 1440]) {
  test(
    "Review analytics and Check efficiency share the pending cohort at " +
      width,
    async ({ page }, info) => {
      await page.setViewportSize({ width, height: 950 });
      await page.emulateMedia({
        colorScheme: width === 1440 || width === 390 ? "dark" : "light",
      });
      const projectId = "project-library",
        projectName = "Library · Invoice processing and vendor approvals";
      const common = {
        asOf: "2026-12-13T10:00:00Z",
        projects: [{ projectId, name: projectName }],
        moreProjects: false,
        page: { hasMore: false },
      };
      await mockAPI(page, async (route, _, url) => {
        const q = url.searchParams;
        if (url.pathname === "/v1/check-efficiency") {
          const partial = q.get("days") === "30";
          const totals = {
            checks: 1,
            amount: "3.25",
            partial: partial ? 1 : 0,
            unavailable: 0,
            confirmed: 2,
            contributors: 1,
            reviewed: 3,
            review: 1,
            evidence: 1,
            estimated: 0,
          };
          const type = {
            key: "document-review",
            name: "document-review",
            totals,
            projectName: "",
            state: "",
          };
          const project = { ...type, key: projectId, name: projectName };
          const check = {
            ...type,
            key: "check-1",
            state: "completed",
            projectName,
            finishedAt: "2026-12-12T10:00:00Z",
          };
          return fulfillJSON(route, {
            ...common,
            current: totals,
            previous: { ...totals, amount: "5" },
            types: [type],
            byProject: [project],
            items: [
              q.get("group") === "check"
                ? check
                : q.get("group") === "project"
                  ? project
                  : type,
            ],
            selected: 1,
            unattributed: 0,
          });
        }
        if (url.pathname !== "/v1/review-analytics")
          return fulfillEmptyPageOrNotFound(route);
        const days = Number(q.get("days"));
        const current = {
          incoming: 10,
          confirmed: 2,
          rejected: 1,
          duplicate: 0,
          timed: 3,
          medianSeconds: 73620,
        };
        const issue = {
          id: "issue-1",
          projectId,
          projectName,
          title: "Invoice approval history is missing from the monthly report",
          state: "review",
          suggested: "high",
          analyst: "",
          createdAt: "2026-12-10T00:00:00Z",
        };
        const items =
          q.get("group") === "cell"
            ? [
                {
                  ...issue,
                  state: "confirmed",
                  analyst: "medium",
                  decidedAt: "2026-12-12T10:00:00Z",
                },
              ]
            : [issue, { ...issue, id: "issue-2", state: "needs-evidence" }];
        return fulfillJSON(route, {
          ...common,
          current,
          previous: { ...current, medianSeconds: 72000 },
          daily: Array.from({ length: days }, (_, i) => ({
            date: new Date(Date.UTC(2026, 11, 13 - days + i))
              .toISOString()
              .slice(0, 10),
            incoming: [2, 1, 3, 1, 2, 0, 1][i] ?? 0,
            reviewed: [1, 0, 2][i] ?? 0,
          })),
          review: 1,
          evidence: 1,
          aged: 0,
          priority: 2,
          cohortOpen: 2,
          ages: [{ key: "week", name: "week", review: 1, evidence: 1 }],
          backlog: [
            { key: projectId, name: projectName, review: 1, evidence: 1 },
          ],
          matrix: [
            { suggested: "high", analyst: "medium", count: 1 },
            { suggested: "high", analyst: "high", count: 1 },
          ],
          selected: items.length,
          items,
        });
      });
      const panel = page.locator("#analytics");
      async function capture(name: string) {
        await expect(panel).toHaveAttribute("aria-busy", "false");
        await page.evaluate(() => window.scrollTo(0, 0));
        const boxes = await panel
          .locator(".controls select")
          .evaluateAll((els) => els.map((e) => e.getBoundingClientRect()));
        expect(boxes[0]!.right).toBeLessThan(boxes[1]!.left);
        await page.screenshot({
          path: info.outputPath(name + ".png"),
          fullPage: true,
        });
        expect(
          await page.evaluate(() => document.documentElement.scrollWidth),
        ).toBe(width);
      }
      await page.goto("/checks?view=efficiency");
      await expect(panel.locator(".kpi").last()).toContainText("$1.63");
      await capture("checks");
      await panel
        .getByLabel("Project", { exact: true })
        .selectOption(projectId);
      await panel.getByLabel("Period").selectOption("30");
      await expect(panel.locator(".kpi").last()).toContainText(
        "Incomplete pricing",
      );
      await panel.locator(".compare-row").click();
      await expect(panel.locator(".data-row")).toContainText("completed");
      await panel.locator(".data-row").click();
      await expect(
        panel.getByRole("link", { name: /Open check/ }),
      ).toHaveAttribute("href", "/checks?check=check-1");
      await capture("partial");
      await panel.getByRole("link", { name: "Review issues" }).click();
      await expect(page).toHaveURL(
        /group=cohort.*days=30.*projectId=project-library/,
      );
      await expect(panel.locator(".col")).toHaveCount(30);
      await expect(panel.locator(".data-row")).toHaveCount(2);
      await panel.getByLabel("Period").selectOption("7");
      await expect(panel.locator(".col")).toHaveCount(7);
      await expect(panel.locator(".kpi").first()).toContainText("66.7%");
      await capture("review");
      await panel
        .getByRole("button", { name: /AI High to analyst Medium/ })
        .click();
      await expect(panel.locator(".data-row")).toHaveCount(1);
      await panel.locator(".data-row").click();
      await expect(
        panel.getByRole("link", { name: "Open issue" }),
      ).toHaveAttribute("href", "/issues/project-library/issue-1?state=all");
      await capture("issue");
    },
  );
}
