import { expectRunScope } from "./support/run-scope";
import { expect, test } from "@playwright/test";
import { installEvalFixture } from "./support/evals";
import {
  mockAPI,
  fulfillJSON,
  fulfillError,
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
          ...(url.searchParams.get("scope") === "all"
            ? {
                byScope: {
                  project: { ...current, timed: 2, count: 2 },
                  eval: { ...current, count: 1, timed: 1 },
                },
              }
            : {}),
          previous,
          projects: [],
          moreProjects: false,
          driver,
          selected: 3,
          asOf: "2026-12-12T11:21:34Z",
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
      await expect(panel).toContainText("6 Dec – 12 Dec · 11:21:34 UTC");
      await expect(panel.getByText("Largest slowdown")).toBeVisible();
      await expectRunScope(panel, "Projects");
      await panel
        .getByRole("group", { name: "Run scope" })
        .getByRole("button", { name: "All", exact: true })
        .click();
      await expectRunScope(panel, "All");
      await expect(
        panel.getByRole("region", { name: "By scope" }),
      ).toContainText("1 run · P90");
      await expect(
        page.getByRole("link", { name: "Spend", exact: true }),
      ).toHaveAttribute("href", "/runs?view=spend&scope=all");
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
      await panel
        .getByRole("group", { name: "Run scope" })
        .getByRole("button", { name: "All", exact: true })
        .click();
      await expect(
        panel.getByRole("region", { name: "By scope" }),
      ).toContainText("1 run · P90");
      await expect(
        page.getByRole("link", { name: "Spend", exact: true }),
      ).toHaveAttribute("href", "/runs?view=spend&scope=all&days=30");
      await expect(panel.locator(".columnhead")).toHaveCount(1);
      expect(
        await page.evaluate(() => {
          const { scrollWidth, clientWidth } = document.documentElement;
          return scrollWidth <= clientWidth;
        }),
      ).toBe(true);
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
      await page.addInitScript(() =>
        localStorage.setItem("contractor.theme", "dark"),
      );
      const fixture = await installEvalFixture(page, { prepared: true });
      const experiment = fixture.state.experiment;
      experiment.state = "finished";
      experiment.freshness = "current";
      experiment.allowedCommands = ["duplicate"];
      experiment.expectedMembers = 4;
      experiment.setup!.repetitions = 1;
      const seriesId = "sha256:" + "a".repeat(64);
      await page.route("**/v1/eval-leaderboard/series**", (route) =>
        fulfillJSON(route, {
          items: [
            {
              seriesId,
              experimentId: experiment.experimentId,
              name: experiment.name,
              projectId: experiment.projectId,
              dataset: experiment.setup!.dataset,
              experimentCount: 1,
              updatedAt: experiment.updatedAt,
            },
          ],
          page: { hasMore: false, nextCursor: null },
        }),
      );
      let partial = false;
      await page.route(
        "**/v1/eval-experiments/experiment-1/{efficiency,leaderboard}**",
        async (route) => {
          const params = new URL(route.request().url()).searchParams;
          const a = {
            variantId: "a",
            passed: 2,
            medianMs: 60000,
            amount: "1.4",
          };
          const b = {
            variantId: "b",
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
          if (
            new URL(route.request().url()).pathname.endsWith("/leaderboard")
          ) {
            return fulfillJSON(route, {
              items: [
                {
                  seriesId,
                  experimentId: experiment.experimentId,
                  name: experiment.name,
                  viewSnapshot: "view-7",
                  total,
                  a: "trace-a@1",
                  b: "trace-b@1",
                },
              ],
              page: { hasMore: false, nextCursor: null },
            });
          }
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
      await page.goto("/evals");
      await page
        .getByRole("link", { name: "Leaderboard", exact: true })
        .click();
      const board = page.getByRole("region", { name: "Rankings" });
      await expect(board.locator(".eh-item")).toHaveCount(2);
      await expect(
        page.getByRole("region", { name: "Selected variant" }),
      ).toContainText("trace-b@1");
      await page.screenshot({
        path: info.outputPath("leaderboard.png"),
        fullPage: true,
      });
      expect(
        await page.evaluate(() => {
          const { scrollWidth, clientWidth } = document.documentElement;
          return scrollWidth <= clientWidth;
        }),
      ).toBe(true);
      await page.getByLabel("Rank by").selectOption("cost");
      await expect(board.locator(".eh-item").first()).toContainText(
        "trace-b@1",
      );
      await page.getByLabel("Minimum pass rate").selectOption("90");
      await expect(board.locator(".eh-item")).toHaveCount(1);
      await page.getByLabel("Minimum pass rate").selectOption("0");
      await page
        .getByRole("link", { name: "1 regression", exact: true })
        .click();
      await expect(page).toHaveURL(/viewSnapshot=view-7&filter=lost/);
      await expect(page.locator(".data-row")).toHaveCount(1);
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
        await page.evaluate(() => {
          const { scrollWidth, clientWidth } = document.documentElement;
          return scrollWidth <= clientWidth;
        }),
      ).toBe(true);
      await page.screenshot({
        path: info.outputPath("efficiency.png"),
        fullPage: true,
      });
      partial = true;
      await panel.getByRole("button", { name: "Reset" }).click();
      await expect(panel.getByText("Missing prices")).toBeVisible();
      await expect(panel.getByText(/28.6%/)).toHaveCount(0);
      await page.goto("/evals/leaderboard?experiment=experiment-1&sort=cost");
      await expect(board).toContainText("Partial prices excluded");
      await expect(board.locator(".eh-count")).toHaveText("0");
      await page.getByRole("button", { name: "Time", exact: true }).click();
      await expect(page.locator(".eh-point")).toHaveCount(2);
    },
  );
}

test("Leaderboard compares only matching revisions and opens each variant's own pair", async ({
  page,
}, info) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.addInitScript(() =>
    localStorage.setItem("contractor.theme", "dark"),
  );
  const fixture = await installEvalFixture(page, { prepared: true });
  const experiments = [
    "Compact extraction",
    "Accuracy ceiling",
    "Fast extraction",
    "Previous revision",
  ].map((name, i) => {
    const exp = structuredClone(fixture.state.experiment);
    exp.state = "finished";
    exp.freshness = "current";
    exp.name = name;
    exp.experimentId = "experiment-" + (i + 1);
    exp.viewSnapshot = "view-" + i;
    exp.allowedCommands = ["duplicate"];
    exp.setup!.variants[0]!.selector = "extract-v1@" + (i + 1);
    exp.setup!.variants[1]!.selector = "extract-v2@" + (i + 1);
    if (i === 3) exp.setup!.dataset!.revision = "old";
    exp.summary!.completeQualityPairs = 4;
    const candidate = exp.summary!.quality.b!.endToEndPass;
    candidate.numerator = [3, 4, 2, 1][i]!;
    candidate.value = candidate.numerator / 4;
    return exp;
  });
  await page.route("**/v1/eval-experiments**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname !== "/v1/eval-experiments") return route.fallback();
    return fulfillJSON(route, {
      items: experiments.map((e) => ({
        experimentId: e.experimentId,
        name: e.name,
        projectId: e.projectId,
        state: e.state,
        controlMode: e.controlMode,
        executionKind: e.executionKind,
        expectedMembers: e.expectedMembers,
        revision: e.revision,
        updatedAt: e.updatedAt,
        freshness: e.freshness,
        summary: e.summary,
        variants: e.setup!.variants.map(({ selector, id }) => ({
          selector,
          id,
        })),
        datasetId: e.setup!.dataset!.id,
        caseCount: 2,
        repetitions: 2,
      })),
      page: { hasMore: false, nextCursor: null },
    });
  });
  const group = (i: number) => "sha256:" + (i === 3 ? "b" : "a").repeat(64);
  await page.clock.install();
  let seriesReads = 0;
  let updated = false;
  let added = false;
  let conflict = false;
  await page.route("**/v1/eval-leaderboard/series**", async (route) => {
    const next = new URL(route.request().url()).searchParams.has("cursor");
    seriesReads++;
    const i = next ? 3 : 0;
    const e = experiments[i]!;
    return fulfillJSON(route, {
      items: [
        {
          seriesId: group(i),
          experimentId: added && !next ? "experiment-5" : e.experimentId,
          name: added && !next ? "Newly finished" : e.name,
          projectId: e.projectId,
          dataset: e.setup!.dataset,
          experimentCount: next ? 1 : added ? 4 : 3,
          updatedAt: e.updatedAt,
        },
      ],
      page: { hasMore: !next, nextCursor: next ? null : "older" },
    });
  });
  const reads: string[] = [];
  await page.route("**/v1/eval-experiments/*/leaderboard**", async (route) => {
    const url = new URL(route.request().url());
    const id = url.pathname.split("/")[3]!;
    reads.push(id);
    const old = id === "experiment-4";
    const next = url.searchParams.has("cursor");
    if (conflict && next) {
      conflict = false;
      return fulfillError(route, 409, "eval_view_changed", "Series updated", {
        details: { kind: "eval", recovery: "reload" },
      });
    }
    const more = !old && !next;
    const items = (old ? [3] : next ? [2] : [0, 1]).map((i) => {
      const e = experiments[i]!;
      const passed = e.summary!.quality.b!.endToEndPass.numerator;
      const both = Math.min(3, passed);
      return {
        seriesId: group(i),
        experimentId: e.experimentId,
        name: updated && i === 0 ? "Updated entry" : e.name,
        viewSnapshot: e.viewSnapshot,
        a: e.setup!.variants[0]!.selector,
        b: e.setup!.variants[1]!.selector,
        total: {
          count: 4,
          priced: 4,
          timed: 4,
          reported: true,
          estimated: false,
          suiteId: "",
          both,
          lost: 3 - both,
          gain: passed - both,
          miss: 4 - Math.max(3, passed),
          unresolved: 0,
          gaps: 0,
          a: {
            variantId: "a",
            passed: 3,
            medianMs: 65000,
            amount: ["0.98", "1.45", "0.58", "0.7"][i],
          },
          b: {
            variantId: "b",
            passed,
            medianMs: 35000,
            amount: ["0.76", "1.6", "0.19", "0.23"][i],
          },
        },
      };
    });
    if (added && !old && !next) {
      items.unshift({
        ...items[0]!,
        experimentId: "experiment-5",
        name: "Newly finished",
        viewSnapshot: "view-5",
      });
    }
    return fulfillJSON(route, {
      items,
      page: { hasMore: more, nextCursor: more ? "more" : null },
    });
  });
  await page.goto("/evals");
  await expect(page.locator(".eh-ex-list li")).toHaveCount(4);
  await page.screenshot({
    path: info.outputPath("experiments.png"),
    fullPage: true,
  });
  await page.getByRole("button", { name: /More passes/ }).click();
  await expect(page.locator(".eh-ex-list li")).toHaveCount(1);
  await page.getByRole("link", { name: "Leaderboard", exact: true }).click();
  const board = page.getByRole("region", { name: "Rankings" });
  await expect(board.locator(".eh-item")).toHaveCount(6);
  expect(reads).not.toContain("experiment-4");
  await board.locator(".eh-item").first().click();
  await expect(
    page.getByRole("region", { name: "Selected variant" }),
  ).toContainText("extract-v2@2");
  await expect(
    page.getByRole("link", { name: /View paired results/ }),
  ).toHaveAttribute("href", /experiment=experiment-2&viewSnapshot=view-1/);
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const labels = await page
    .locator(".eh-point span:visible")
    .evaluateAll((els) => els.map((el) => el.getBoundingClientRect().toJSON()));
  expect(labels).toHaveLength(6);
  for (const [i, a] of labels.entries()) {
    for (const b of labels.slice(i + 1)) {
      expect(
        a.right + 6 <= b.left ||
          b.right + 6 <= a.left ||
          a.top >= b.bottom ||
          b.top >= a.bottom,
      ).toBe(true);
    }
  }
  await page.screenshot({
    path: info.outputPath("rankings.png"),
    fullPage: true,
  });
  expect(seriesReads).toBeGreaterThanOrEqual(2);
  await expect(page.getByText("3 experiments", { exact: true })).toBeVisible();
  updated = true;
  conflict = true;
  const before = reads.length;
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(board).toContainText("Updated entry");
  expect(reads.length - before).toBe(4);
  await expect(
    page.getByRole("region", { name: "Selected variant" }),
  ).toContainText("extract-v2@2");
  added = true;
  await page.clock.fastForward(21_000);
  await expect(board.locator(".eh-item")).toHaveCount(8);
  await expect(page.getByText("4 experiments", { exact: true })).toBeVisible();
  await expect(page.getByText("Latest · Newly finished")).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Selected variant" }),
  ).toContainText("extract-v2@2");
  await page.getByRole("button", { name: /Change series/ }).click();
  await page.screenshot({
    path: info.outputPath("series-picker.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(
    page.getByRole("searchbox", { name: "Search series" }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.screenshot({
    path: info.outputPath("series-phone.png"),
    fullPage: true,
  });
  await page
    .getByRole("searchbox", { name: "Search series" })
    .fill("Previous revision");
  await page.getByRole("button", { name: /Previous revision/ }).click();
  await expect(page).toHaveURL(/experiment=experiment-4$/);
  await expect(board.locator(".eh-item")).toHaveCount(2);
  await expect(board).toContainText("Previous revision");
});

test("Analytics tabs carry shared filters but drop local drilldown", async ({
  page,
}) => {
  await mockAPI(page, async (route, _, url) => {
    if (url.pathname === "/v1/queue/control")
      return fulfillJSON(route, { paused: false, revision: "0" }, 200, {
        etag: '"0"',
      });
    if (url.pathname.startsWith("/v1/run-"))
      return fulfillError(route, 400, "invalid_request");
    return fulfillEmptyPageOrNotFound(route);
  });
  await page.goto(
    "/runs?view=spend&scope=all&projectId=project_A&days=30&group=run&facet=day&value=2026-12-01",
  );
  for (const name of ["Failures", "Performance", "Spend"]) {
    await page
      .getByRole("navigation", { name: "Run views" })
      .getByRole("link", { name, exact: true })
      .click();
    await expect(page).toHaveURL(
      new RegExp(
        "/runs\\?view=" +
          name.toLowerCase() +
          "&scope=all&projectId=project_A&days=30$",
      ),
    );
  }
});
