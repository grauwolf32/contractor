import { expect, test } from "@playwright/test";
import { installEvalFixture } from "./support/evals";
import {
  mockAPI,
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
} from "./support/mock-api";

for (const width of [390, 1440]) {
  test(
    "Run performance retains the overview when drilling in at " + width,
    async ({ page }, info) => {
      await page.setViewportSize({ width, height: 950 });
      await mockAPI(page, async (route, _, url) => {
        if (url.pathname === "/v1/queue/control")
          return fulfillJSON(route, { paused: false, revision: "0" }, 200, {
            etag: '"0"',
          });
        if (url.pathname !== "/v1/run-performance")
          return fulfillEmptyPageOrNotFound(route);
        const days = Number(url.searchParams.get("days"));
        const empty = {
          count: 0,
          timed: 0,
          p90Ms: null,
          elapsedMs: null,
          beforeMs: null,
          afterMs: null,
        };
        const current = {
          count: 3,
          timed: 3,
          beforeMs: 40000,
          afterMs: 110000,
          elapsedMs: 150000,
          p90Ms: 150000,
        };
        const previous = {
          ...current,
          beforeMs: 10000,
          elapsedMs: 120000,
          p90Ms: 120000,
        };
        const driver = {
          key: "document-review",
          name: "document-review",
          current,
          previous,
        };
        const runs = url.searchParams.get("group") === "run";
        return fulfillJSON(route, {
          current,
          previous,
          projects: [],
          moreProjects: false,
          driver,
          selected: 3,
          daily: Array.from({ length: days }, (_, i) => ({
            day: new Date(Date.UTC(2026, 11, 13 - days + i))
              .toISOString()
              .slice(0, 10),
            stats: i === days - 1 ? current : empty,
          })),
          items: runs
            ? [1, 2, 3].map((i) => ({
                key: "run-" + i,
                name: "document-review@1",
                run: {
                  createdAt: "2026-12-12T10:00:00Z",
                  startedAt: "2026-12-12T10:00:40Z",
                  finishedAt: "2026-12-12T10:02:30Z",
                  state: "succeeded",
                  projectName: "Library",
                },
              }))
            : [driver],
          page: { hasMore: false },
        });
      });
      await page.goto("/runs?view=performance");
      const panel = page.getByRole("region", { name: "Performance analytics" });
      await expect(panel.getByText("Largest slowdown")).toBeVisible();
      await expect(panel.locator(".kpi").first()).toContainText("2m 30s");
      await panel
        .getByRole("button", { name: "P90 elapsed", exact: true })
        .click();
      await expect(panel.locator(".line")).toHaveCount(0);
      await panel.getByRole("button", { name: /View 3 runs/ }).click();
      await expect(page).toHaveURL(/facet=workflow/);
      await panel.locator(".data-row").first().click();
      await expect(panel.getByRole("link", { name: /run-1/ })).toHaveAttribute(
        "href",
        "/runs/run-1",
      );
      await panel.getByLabel("Period").selectOption("30");
      await expect(panel.locator(".col")).toHaveCount(30);
      await expect(panel.getByText("Largest slowdown")).toBeVisible();
      await expect(panel.locator(".columnhead")).toHaveCount(1);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toEqual(width);
      await page.screenshot({
        path: info.outputPath("performance.png"),
        fullPage: true,
      });
    },
  );
  test(
    "Eval efficiency compares paired cases and discloses missing costs at " +
      width,
    async ({ page }, info) => {
      await page.setViewportSize({ width, height: 950 });
      await installEvalFixture(page, { prepared: true });
      let partial = false;
      await page.route(
        "**/v1/eval-experiments/experiment-1/efficiency**",
        async (route) => {
          const params = new URL(route.request().url()).searchParams;
          const a = {
            variantId: "baseline",
            passed: 2,
            medianMs: 60000,
            amount: "1.4",
          };
          const b = {
            variantId: "candidate",
            passed: 1,
            medianMs: 40000,
            amount: partial ? "0.25" : "0.5",
          };
          const total = {
            suiteId: "",
            count: 2,
            timed: 2,
            priced: partial ? 1 : 2,
            reported: true,
            estimated: false,
            gaps: partial ? 1 : 0,
            both: 1,
            lost: 1,
            gain: 0,
            unresolved: 0,
            miss: 0,
            a,
            b,
          };
          const items = ["lost", "both"]
            .map((outcome, i) => ({
              pairId: String(i).repeat(64),
              caseId: "case-" + i,
              suiteId: "documents",
              sample: 1,
              ordinal: i,
              outcome,
              a: { pass: true, amount: "0.7", durationMs: 60000, priced: true },
              b: {
                pass: i === 1,
                amount: i === 0 && partial ? null : "0.25",
                priced: !partial || i === 1,
                durationMs: 40000,
              },
            }))
            .filter(
              (r) =>
                params.get("filter") === "all" ||
                r.outcome === params.get("filter"),
            );
          return fulfillJSON(route, {
            viewSnapshot: "view-7",
            freshness: "current",
            total,
            suites: [{ ...total, suiteId: "documents" }],
            moreSuites: false,
            items,
            filteredCount: items.length,
            page: { hasMore: false, nextCursor: null },
          });
        },
      );
      await page.goto("/evals/experiments/experiment-1/efficiency");
      const panel = page.getByRole("region", { name: "Eval efficiency" });
      await expect(panel.locator(".kpi").first()).toContainText("$0.50");
      await expect(panel.locator(".kpi").first()).toContainText("−28.6%");
      await expect(panel.getByText("Lower cost, fewer passes")).toBeVisible();
      await panel
        .getByRole("button", { name: "Pass rate", exact: true })
        .click();
      await panel.getByRole("button", { name: /Review 1 regression/ }).click();
      await expect(panel.locator(".data-row")).toHaveCount(1);
      await panel.locator(".outcome-grid button").first().click();
      await expect(
        panel.getByRole("link", { name: /Open comparison/ }),
      ).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toEqual(width);
      await page.screenshot({
        path: info.outputPath("efficiency.png"),
        fullPage: true,
      });
      partial = true;
      await panel.getByRole("button", { name: "Reset" }).click();
      await expect(panel.getByText("Missing prices")).toBeVisible();
      await expect(panel.getByText(/28.6%/)).toHaveCount(0);
    },
  );
}
