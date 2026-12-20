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
            date: new Date(Date.UTC(2026, 11, 14 - days + i))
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
          await page.evaluate(() => {
            const { scrollWidth, clientWidth } = document.documentElement;
            return scrollWidth <= clientWidth;
          }),
        ).toBe(true);
      }
      await page.goto("/checks?view=efficiency");
      await expect(panel.locator(".kpi").last()).toContainText("$1.63");
      await expect(panel).toContainText("7 Dec – 13 Dec · 10:00:00 UTC");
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
      await expect(panel.locator(".coverage")).toContainText(
        "14 Nov – 13 Dec UTC",
      );
      await expect(panel.locator(".data-row")).toHaveCount(2);
      await panel.getByLabel("Period").selectOption("7");
      await expect(panel.locator(".col")).toHaveCount(7);
      await expect(panel.locator(".coverage")).toContainText(
        "7 Dec – 13 Dec UTC",
      );
      await expect(panel.locator(".col").last()).toHaveAttribute(
        "aria-label",
        /^2026-12-13,/,
      );
      await expect(panel.locator(".kpi").first()).toContainText("66.7%");
      await expect(panel).toContainText("1 of 2 matched");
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

test("Review follows today's decisions only while visible on the first page", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 900 });
  await page.clock.install();
  let requests = 0;
  let confirmed = 0;
  const projectId = "project-library";
  const projectName = "Library";
  const empty = {
    incoming: 0,
    confirmed: 0,
    rejected: 0,
    duplicate: 0,
    timed: 0,
  };
  await mockAPI(page, async (route, _, url) => {
    if (url.pathname !== "/v1/review-analytics")
      return fulfillEmptyPageOrNotFound(route);
    requests++;
    const more = url.searchParams.has("cursor");
    const items = Array.from({ length: more ? 1 : 10 }, (_, i) => ({
      id: "issue-" + (more ? 11 : i + 1),
      projectId,
      projectName,
      title: "Monthly report " + (more ? 11 : i + 1),
      state: "review",
      suggested: "high",
      analyst: "",
      createdAt: "2026-12-11T00:00:00Z",
    }));
    return fulfillJSON(route, {
      asOf: confirmed
        ? "2026-12-13T20:01:20+03:00"
        : "2026-12-13T20:01:00+03:00",
      current: { ...empty, incoming: 11, confirmed, timed: confirmed },
      previous: empty,
      projects: [{ projectId, name: projectName }],
      moreProjects: false,
      daily: Array.from({ length: 7 }, (_, i) => ({
        date: new Date(Date.UTC(2026, 11, 7 + i)).toISOString().slice(0, 10),
        incoming: i === 4 ? 11 : 0,
        reviewed: i === 6 ? confirmed : 0,
      })),
      matrix: confirmed
        ? [{ suggested: "high", analyst: "critical", count: confirmed }]
        : [],
      ages: [{ key: "three", name: "three", review: 11, evidence: 0 }],
      backlog: [{ key: projectId, name: projectName, review: 11, evidence: 0 }],
      review: 11,
      evidence: 0,
      aged: 0,
      priority: 11,
      cohortOpen: 0,
      selected: 11,
      items,
      page: more
        ? { hasMore: false }
        : { hasMore: true, nextCursor: "page-two" },
    });
  });
  const panel = page.locator("#analytics");
  await page.goto(
    "/issues?view=review&days=7&projectId=project-library&order=newest",
  );
  await expect(panel).toContainText("No confirmed issues in this period");
  const matrix = panel.getByRole("button", {
    name: /AI High to analyst Critical/,
  });
  confirmed = 1;
  await page.clock.fastForward(20_001);
  await expect(matrix).toBeVisible();
  await expect(panel).toContainText("17:01:20 UTC");
  await expect(page).toHaveURL(/projectId=project-library&order=newest$/);
  expect(requests).toBe(2);

  const visibility = async (state: "hidden" | "visible") =>
    page.evaluate((value) => {
      Object.defineProperty(document, "visibilityState", {
        configurable: true,
        value,
      });
      document.dispatchEvent(new Event("visibilitychange"));
    }, state);
  await visibility("hidden");
  await page.clock.fastForward(60_000);
  await visibility("visible");
  confirmed = 2;
  await page.clock.fastForward(20_001);
  await expect(matrix).toHaveText("2");
  expect(requests).toBe(3);

  await panel.getByRole("button", { name: "Next", exact: true }).click();
  await expect(panel).toContainText("Monthly report 11");
  await expect(panel).toContainText("Auto-refresh paused");
  await page.clock.fastForward(60_000);
  await expect(page).toHaveURL(/cursor=page-two/);
  expect(requests).toBe(4);
  await panel.getByRole("button", { name: "Resume live" }).click();
  await expect(page).toHaveURL(/projectId=project-library&order=newest$/);
  await expect(panel).toContainText("Auto-refresh 20s");
  await expect(panel).toHaveAttribute("aria-busy", "false");
  await page.getByRole("link", { name: "All issues", exact: true }).click();
  await expect(panel).toHaveCount(0);
  const last = requests;
  await page.clock.fastForward(60_000);
  expect(requests).toBe(last);
});
