import { tmpdir } from "node:os";
import { join } from "node:path";
import { expectRunScope, expectScopeButtons } from "./support/run-scope";
import { ARTIFACT_STORAGE_TIMESTAMPS, project } from "../src/test/builders";
import { expect, test, type Page } from "@playwright/test";

import {
  runStatus,
  stageContract,
  workflowResource,
} from "../src/test/builders-execution";
import {
  fulfillContent,
  fulfillError,
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
} from "./support/mock-api";

async function installRunsAPI(page: Page): Promise<void> {
  await mockAPI(page, async (route, _request, url) => {
    if (url.pathname === "/v1/runs/run-completed-browser") {
      await fulfillJSON(
        route,
        runStatus("run-completed-browser", {
          workflow: "browser-workflow@1",
          state: "succeeded",
          deletable: true,
        }),
      );
      return;
    }
    if (url.pathname === "/v1/workflows/browser-workflow/versions/1") {
      await fulfillJSON(route, workflowResource("browser-workflow", "1"));
      return;
    }
    if (url.pathname === "/v1/queue/control") {
      await fulfillJSON(route, { paused: false, revision: "0" }, 200, {
        etag: '"0"',
      });
      return;
    }
    if (url.pathname === "/v1/queue") {
      await fulfillJSON(route, {
        items: [
          {
            runId: "run-active-browser",
            workflow: "browser-workflow@1",
            state: url.searchParams.get("state") ?? "running",
            labels: {},
            eventCursor: { generation: "events-browser", sequence: "1" },
            createdAt: "2026-09-05T08:00:00Z",
            updatedAt: "2026-09-05T08:01:00Z",
          },
        ],
        page: { hasMore: false },
      });
      return;
    }
    if (url.pathname === "/v1/runs") {
      await fulfillJSON(route, {
        items: [
          {
            runId: "run-completed-browser",
            workflow: "browser-workflow@1",
            state: "succeeded",
            deletable: true,
            labels: {},
            createdAt: "2026-09-05T07:00:00Z",
            updatedAt: "2026-09-05T07:02:00Z",
            finishedAt: "2026-09-05T07:02:00Z",
          },
        ],
        page: { hasMore: false },
      });
      return;
    }
    await fulfillEmptyPageOrNotFound(route);
  });
}

async function installRunResultAPI(
  page: Page,
  resultRequests: URL[],
): Promise<void> {
  const source = "browser primary result";
  const report = {
    namespace: "outputs",
    name: "report",
    revision: "report-browser-r1",
  };
  await mockAPI(page, async (route, _request, url) => {
    if (url.pathname === "/v1/runs/run-result-browser") {
      await fulfillJSON(
        route,
        runStatus("run-result-browser", {
          workflow: "browser-result@1",
          outputs: { report },
          createdAt: "2026-09-07T08:00:00Z",
          updatedAt: "2026-09-07T08:01:00Z",
          finishedAt: "2026-09-07T08:01:00Z",
        }),
      );
      return;
    }
    if (url.pathname === "/v1/workflows/browser-result/versions/1") {
      resultRequests.push(url);
      await fulfillJSON(
        route,
        workflowResource("browser-result", "1", {
          entryStage: "render",
          outputs: {
            report: {
              required: true,
              mediaTypes: ["text/plain"],
              primary: true,
            },
            trace: {
              required: false,
              mediaTypes: ["application/json"],
            },
          },
          stages: { render: stageContract() },
        }),
      );
      return;
    }
    if (
      url.pathname ===
      "/v1/runs/run-result-browser/artifacts/outputs/report/metadata"
    ) {
      resultRequests.push(url);
      await fulfillJSON(route, {
        canUploadNewVersion: false,
        storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
        artifact: report,
        mediaType: "text/plain",
        size: source.length,
        current: true,
        frozen: true,
        createdAt: "2026-09-07T08:01:00Z",
      });
      return;
    }
    if (
      url.pathname === "/v1/runs/run-result-browser/artifacts/outputs/report"
    ) {
      resultRequests.push(url);
      await fulfillContent(route, source, "text/plain");
      return;
    }
    await fulfillEmptyPageOrNotFound(route);
  });
}

test("Runs defaults to Queue and keeps terminal history in Completed", async ({
  page,
}) => {
  await installRunsAPI(page);

  await page.goto("/runs");
  await expect(
    page.getByRole("link", { name: "run-active-browser" }),
  ).toBeVisible();
  const primary = page.getByRole("navigation", {
    name: "Primary navigation",
  });
  await expect(primary.getByRole("link", { name: "Queue" })).toHaveCount(0);
  await expect(primary.getByRole("link", { name: "Runs" })).toHaveAttribute(
    "aria-current",
    "page",
  );
  const views = page.getByRole("navigation", { name: "Run views" });
  await expect(views.getByRole("link", { name: /Queue/ })).toHaveAttribute(
    "aria-current",
    "page",
  );
  await views.getByRole("link", { name: /Completed/ }).click();
  await expect(page).toHaveURL(/\/runs\?view=completed$/);
  await expect(
    page.getByRole("link", { name: "run-completed-browser" }),
  ).toBeVisible();
  await expect(views.getByRole("link", { name: /Completed/ })).toHaveAttribute(
    "aria-current",
    "page",
  );
  await page.setViewportSize({ width: 320, height: 568 });
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
    .toBe(320);
});

for (const theme of ["light", "dark", "black"]) {
  test(`Queue keeps its two segmented filters usable in ${theme}`, async ({
    page,
  }) => {
    await page.addInitScript(
      (value) => localStorage.setItem("contractor.theme", value),
      theme,
    );
    await installRunsAPI(page);
    await page.goto("/runs");
    const toolbar = page.locator(".runs-queue .runs-toolbar");
    const state = toolbar.getByRole("group", { name: "State" });
    const context = toolbar.getByRole("group", { name: "Context" });
    const more = state.getByRole("combobox", { name: "More states" });
    await expect(state.getByRole("button")).toHaveText([
      "All",
      "Needs answer",
      "Running",
    ]);
    await page.evaluate(() => document.fonts.ready);
    await toolbar.screenshot({
      path: join(tmpdir(), `queue-toolbar-${theme}.png`),
    });
    await state.getByRole("button", { name: "Running" }).click();
    await context.getByRole("button", { name: "Standalone" }).click();
    await expect(page).toHaveURL(
      /\/runs\?state=running&membership=standalone$/,
    );
    await expect(state.getByRole("button", { pressed: true })).toHaveText(
      "Running",
    );
    await expect(context.getByRole("button", { pressed: true })).toHaveText(
      "Standalone",
    );
    await expect(
      page.getByRole("link", { name: "run-active-browser" }),
    ).toBeVisible();
    for (const width of [1440, 1024, 760, 600, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      const refresh = (await toolbar
        .getByRole("button", { name: "Refresh" })
        .boundingBox())!;
      for (const group of [state, context]) {
        const layout = await group.evaluate((node) => {
          const buttons = Array.from(
            node.querySelectorAll<HTMLElement>("button, select"),
          );
          const box = node.getBoundingClientRect();
          return {
            background: getComputedStyle(node).backgroundColor,
            left: box.left,
            right: box.right,
            top: box.top,
            fits: buttons.every(
              (button) =>
                button.scrollWidth <= button.clientWidth + 1 &&
                button.getBoundingClientRect().right <= box.right + 1,
            ),
            rows: new Set(buttons.map((b) => b.offsetTop)).size,
            colors: new Set(
              buttons.map((b) => getComputedStyle(b).backgroundColor),
            ).size,
          };
        });
        expect(layout.background).not.toBe("rgba(0, 0, 0, 0)");
        expect(layout.fits).toBe(true);
        expect(layout.colors).toBeGreaterThan(1);
        expect(
          layout.right <= refresh.x || layout.top >= refresh.y + refresh.height,
        ).toBe(true);
        expect(layout.rows).toBe(width === 320 ? 2 : 1);
      }
      const initial = (await state.boundingBox())!;
      if (width >= 1024) {
        expect((await context.boundingBox())!.y).toBe(initial.y);
      }
      await more.selectOption("cancelling");
      await expect(more).toHaveValue("cancelling");
      await expect(more).toHaveAttribute("data-selected", "");
      await expect(state.getByRole("button", { pressed: true })).toHaveCount(0);
      expect(await state.boundingBox()).toEqual(initial);
      if (width === 390)
        await toolbar.screenshot({
          path: join(tmpdir(), `queue-toolbar-${theme}-390.png`),
        });
      await state.getByRole("button", { name: "Running" }).click();
      await expect(more).toHaveValue("");
      expect(
        await page.evaluate(() => {
          const { scrollWidth, clientWidth } = document.documentElement;
          return scrollWidth <= clientWidth;
        }),
      ).toBe(true);
      await page.screenshot({
        path: join(tmpdir(), `queue-switches-${theme}-${width}.png`),
        animations: "disabled",
      });
    }
  });
}

test("long Workflow identities fit the Run facts on phones", async ({
  page,
}) => {
  const name = "audit-browser-workflow-with-a-long-retained-name";
  const workflow = name + "@1";
  await mockAPI(page, async (route, _request, url) => {
    if (url.pathname === "/v1/runs/run-browser-long")
      return fulfillJSON(
        route,
        runStatus("run-browser-long", { workflow, state: "succeeded" }),
      );
    if (url.pathname === "/v1/workflows/" + name + "/versions/1")
      return fulfillJSON(route, workflowResource(name, "1"));
    return fulfillEmptyPageOrNotFound(route);
  });
  await page.goto("/runs/run-browser-long");
  const chip = page.getByRole("button", {
    name: "Copy workflow version",
    exact: true,
  });
  await expect(chip).toBeVisible();
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    await expect(chip).toBeInViewport();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBe(width);
  }
});

test("Run results expose the declared primary output with one bounded action", async ({
  page,
}) => {
  const resultRequests: URL[] = [];
  await installRunResultAPI(page, resultRequests);

  await page.goto("/runs/run-result-browser");
  await expect(page.getByText("Declared primary result")).toBeVisible();
  await expect(page.getByRole("heading", { name: "trace" })).toBeVisible();
  expect(resultRequests.map((url) => url.pathname)).toEqual([
    "/v1/workflows/browser-result/versions/1",
  ]);

  await page.getByRole("button", { name: "Preview" }).click();
  await expect(page.locator("pre.artifact-preview")).toContainText(
    "browser primary result",
  );
  expect(resultRequests.map((url) => url.pathname)).toEqual([
    "/v1/workflows/browser-result/versions/1",
    "/v1/runs/run-result-browser/artifacts/outputs/report/metadata",
    "/v1/runs/run-result-browser/artifacts/outputs/report",
  ]);
  await expect(
    page.getByRole("button", { name: "Load preview", exact: true }),
  ).toHaveCount(0);
});

for (const theme of ["light", "dark", "black"]) {
  test(`retains the source Runs list without switches in ${theme}`, async ({
    page,
  }, testInfo) => {
    await page.addInitScript(
      (theme) => localStorage.setItem("contractor.theme", theme),
      theme,
    );
    await installRunsAPI(page);
    const requests: string[] = [];
    page.on("request", (request) => {
      if (new URL(request.url()).pathname === "/v1/runs")
        requests.push(request.url());
    });
    const source = "/runs?view=completed&state=succeeded&cursor=kept-page";
    await page.goto(source);
    await page
      .getByRole("link", { name: "run-completed-browser", exact: true })
      .click();
    const pane = page.getByRole("region", { name: "Source Runs", exact: true });
    const row = pane.getByRole("link", { name: /run-completed-browser/ });
    await expect(row).toHaveAttribute("aria-current", "true");
    await expect(pane.getByRole("combobox")).toHaveCount(0);
    await expect(pane.getByRole("tab")).toHaveCount(0);
    await expect(
      pane.getByRole("link", { name: "Queue", exact: true }),
    ).toHaveCount(0);
    expect(requests.length).toBeGreaterThan(0);
    for (const request of requests) {
      const params = new URL(request).searchParams;
      expect(params.get("cursor")).toBe("kept-page");
      expect(params.get("state")).toBe("succeeded");
      expect(params.get("lifecycle")).toBe("terminal");
    }
    await page.screenshot({
      path: testInfo.outputPath(`source-runs-${theme}-1440.png`),
    });
    for (const width of [390, 320]) {
      await page.setViewportSize({ width, height: 844 });
      await expect(pane).toBeHidden();
      await expect(
        page.getByRole("heading", { name: "browser-workflow", exact: true }),
      ).toBeVisible();
      await expect
        .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
        .toBe(width);
      await page.screenshot({
        path: testInfo.outputPath(`source-runs-${theme}-${width}.png`),
      });
    }
    await page
      .getByRole("link", { name: "Back to Completed", exact: true })
      .click();
    await expect(page).toHaveURL(
      new RegExp("/runs\\?view=completed&state=succeeded&cursor=kept-page$"),
    );
    await expect(
      page.getByRole("link", { name: "run-completed-browser", exact: true }),
    ).toBeVisible();
  });
}

test("Failures keeps the period totals and source page when drilling into a cause", async ({
  page,
}) => {
  const reads: URL[] = [];
  await mockAPI(page, async (route, _request, url) => {
    if (url.pathname === "/v1/queue/control") {
      await fulfillJSON(route, { paused: false, revision: "0" }, 200, {
        etag: '"0"',
      });
      return;
    }
    if (url.pathname === "/v1/run-failures") {
      reads.push(url);
      const q = url.searchParams;
      const days = Number(q.get("days"));
      const empty = q.get("scope") === "eval";
      const partial = {
        amount: "0.300000000000000001",
        partial: 1,
        unavailable: 0,
        basis: "reported",
      };
      const unknown = {
        amount: null,
        partial: 0,
        unavailable: 1,
        basis: "none",
      };
      const example = {
        runId: "run-failed-browser",
        workflow: "browser-workflow@1",
        projectName: "Checkout",
        stage: "assemble",
        code: "worker_deadline_exceeded",
        finishedAt: "2026-12-13T10:00:00Z",
        amount: partial.amount,
        basis: "reported",
        coverage: "partial",
      };
      const unpriced = {
        ...example,
        runId: "run-unknown",
        code: "unknown",
        amount: null,
        basis: "none",
        coverage: "unavailable",
      };
      const next = q.get("cursor");
      await fulfillJSON(route, {
        failed: empty ? 0 : 2,
        succeeded: empty ? 0 : 8,
        cancelled: empty ? 0 : 3,
        previousFailed: 1,
        previousSucceeded: 9,
        affectedProjects: empty ? 0 : 1,
        projectCount: empty ? 0 : 1,
        spend: empty
          ? { ...unknown, amount: "0", unavailable: 0 }
          : { ...partial, unavailable: 1 },
        causes: empty
          ? []
          : [
              { key: example.code, failed: 1, spend: partial },
              { key: "unknown", failed: 1, spend: unknown },
            ],
        daily: Array.from({ length: days }, (_, i) => ({
          day: new Date(Date.UTC(2026, 11, 14 - days + i))
            .toISOString()
            .slice(0, 10),
          failed: !empty && i === days - 1 ? 2 : 0,
        })),
        projects: empty ? [] : [{ projectId: "project-a", name: "Checkout" }],
        moreProjects: false,
        items: empty
          ? []
          : next || q.get("cause") === "unknown"
            ? [unpriced]
            : [example],
        page:
          empty || next || q.has("cause")
            ? { hasMore: false }
            : { hasMore: true, nextCursor: "next-page" },
      });
      return;
    }
    if (url.pathname === "/v1/runs/run-failed-browser") {
      await fulfillJSON(
        route,
        runStatus("run-failed-browser", {
          state: "failed",
          workflow: "browser-workflow@1",
          finishedAt: "2026-12-13T10:00:00Z",
        }),
      );
      return;
    }
    if (url.pathname === "/v1/workflows/browser-workflow/versions/1") {
      await fulfillJSON(route, workflowResource("browser-workflow", "1"));
      return;
    }
    await fulfillEmptyPageOrNotFound(route);
  });
  await page.goto("/runs?view=completed");
  await page
    .getByRole("navigation", { name: "Run views" })
    .getByRole("link", { name: "Failures" })
    .click();
  const panel = page.getByRole("region", { name: "Failure analytics" });
  await expectRunScope(panel, "Projects");
  await expect(panel.getByText("20.0%", { exact: true })).toBeVisible();
  await expect(panel.getByText("+10.0 pp vs prior 7 days")).toBeVisible();
  await expect(panel.getByText("1 partial · 1 unpriced")).toBeVisible();
  await expect(panel.getByText("$0.30", { exact: true }).first()).toBeVisible();
  await panel.getByRole("combobox", { name: "Period" }).selectOption("30");
  await expect(panel.getByRole("img", { name: /failed run/ })).toHaveCount(30);
  await panel
    .getByRole("combobox", { name: "Project", exact: true })
    .selectOption("project-a");
  await panel.getByRole("button", { name: "Next", exact: true }).click();
  await expect(panel.locator("summary")).toContainText("Cause unavailable");
  await panel.getByRole("button", { name: /Worker timed out/ }).click();
  await expect(panel.locator("summary")).toContainText("Worker timed out");
  await expect(panel.getByText("20.0%")).toBeVisible();
  expect(reads.at(-1)?.searchParams.has("cursor")).toBe(false);
  expect(reads.at(-1)?.searchParams.get("cause")).toBe(
    "worker_deadline_exceeded",
  );
  const source = page.url();
  await panel.locator("summary").click();
  await expect(
    panel.locator("details").getByText("0.300000000000000001 USD · Reported"),
  ).toBeVisible();
  await panel.getByRole("link", { name: "Open Run →" }).click();
  await expect(page).toHaveURL(/\/runs\/run-failed-browser$/);
  const pane = page.getByRole("region", { name: "Source Runs", exact: true });
  await expect(
    pane.getByRole("link", { name: /run-failed-browser/ }),
  ).toHaveAttribute("aria-current", "true");
  await pane.getByRole("link", { name: "Back to Failures" }).click();
  await expect(page).toHaveURL(source);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(
    panel.getByRole("button", { name: /Clear cause/ }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await panel
    .getByRole("group", { name: "Run scope" })
    .getByRole("button", { name: "Evals" })
    .click();
  await expect(panel.getByText("No failed runs in this period.")).toBeVisible();
  await expectRunScope(panel, "Evals");
  await page.setViewportSize({ width: 320, height: 740 });
  await expectRunScope(panel, "Evals");
  expect(reads.at(-1)?.searchParams.has("projectId")).toBe(false);
  expect(reads.at(-1)?.searchParams.has("cause")).toBe(false);
  await expect(
    page.getByRole("link", { name: "Completed", exact: true }),
  ).toHaveAttribute("href", "/runs?view=completed&scope=eval");
});

for (const theme of ["light", "dark", "black"]) {
  test(`Completed filters the terminal page by source in ${theme}`, async ({
    page,
  }) => {
    await page.addInitScript(
      (value) => localStorage.setItem("contractor.theme", value),
      theme,
    );
    const rows = ["invoice-review", "order-summary", "delivery-status"].map(
      (name, i) => ({
        runId: "run_" + (i + 1).toString().repeat(32),
        workflow: name + "@1",
        labels: i === 1 ? { "eval.name": "Order quality" } : {},
        state: i === 2 ? "failed" : "succeeded",
        deletable: false,
        createdAt: "2026-12-15T10:00:00Z",
        updatedAt: "2026-12-15T10:0" + (i + 1) + ":00Z",
        finishedAt: "2026-12-15T10:0" + (i + 1) + ":00Z",
      }),
    );
    await mockAPI(page, async (route, _, url) => {
      if (url.pathname === "/v1/queue/control")
        return fulfillJSON(route, { paused: false, revision: "0" }, 200, {
          etag: '"0"',
        });
      if (url.pathname !== "/v1/runs") return fulfillEmptyPageOrNotFound(route);
      const scope = url.searchParams.get("scope");
      expect(url.searchParams.get("lifecycle")).toBe("terminal");
      expect(url.searchParams.has("label")).toBe(false);
      expect([null, "project", "eval"]).toContain(scope);
      return fulfillJSON(route, {
        items:
          scope === null
            ? rows
            : scope === "project"
              ? rows.slice(0, 1)
              : rows.slice(1),
        page: { hasMore: false },
      });
    });
    await page.goto("/runs?view=completed");
    const summary = page.getByRole("region", {
      name: "Completed Runs on this page",
    });
    const toolbar = page.locator(".runs-completed-toolbar");
    const sources = toolbar.getByRole("group", { name: "Run scope" });
    await expect(summary).toContainText("1 run on this page");
    await expectScopeButtons(toolbar, "Projects");
    await sources.getByRole("button", { name: "All" }).click();
    await expect(summary).toContainText("3 runs on this page");
    await expectScopeButtons(toolbar, "All");
    await sources.getByRole("button", { name: "Evals" }).click();
    await expect(summary).toContainText("2 runs on this page");
    await expect(
      page.getByRole("link", { name: "delivery-status@1" }),
    ).toBeVisible();
    await expect(
      page.getByRole("link", { name: "invoice-review@1" }),
    ).toHaveCount(0);
    await page.reload();
    await expect(summary).toContainText("2 runs on this page");
    for (const width of [1440, 760, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      const scope = await expectScopeButtons(toolbar, "Evals");
      const filters = await toolbar
        .getByRole("button", { name: "Metadata & eval filters" })
        .boundingBox();
      expect(filters!.x).toBeGreaterThanOrEqual(scope.x + scope.width);
      expect(Math.abs(filters!.y - scope.y)).toBeLessThan(3);
      expect(
        await page.evaluate(() => {
          const { scrollWidth, clientWidth } = document.documentElement;
          return scrollWidth <= clientWidth;
        }),
      ).toBe(true);
      await page.screenshot({
        path: join(tmpdir(), `completed-scope-${theme}-${width}.png`),
        animations: "disabled",
      });
    }
  });
}

test("Completed shows page outcomes, elapsed time and removable exact filters", async ({
  page,
}, testInfo) => {
  await page.addInitScript(() =>
    localStorage.setItem("contractor.theme", "dark"),
  );
  const list = ["succeeded", "failed", "cancelled", "succeeded"].map(
    (state, i) => ({
      runId: "run_0123456789abcdef0123456789abcde" + i,
      projectId: "project-billing",
      workflow: [
        "invoice-processing@1",
        "delivery-status@2",
        "invoice-processing@2",
        "order-summary@1",
      ][i],
      state,
      deletable: true,
      labels: {
        team: "checkout",
        purpose: "eval",
        "eval.id": "sample=01",
        "eval.leg": "a",
      },
      createdAt: "2026-12-13T10:00:00Z",
      updatedAt: "2026-12-13T10:0" + (i + 1) + ":00Z",
      finishedAt: "2026-12-13T10:0" + (i + 1) + ":00Z",
    }),
  );
  await mockAPI(page, async (route, _request, url) => {
    if (url.pathname === "/v1/queue/control")
      return fulfillJSON(route, { paused: false, revision: "0" }, 200, {
        etag: '"0"',
      });
    if (url.pathname === "/v1/projects")
      return fulfillJSON(route, {
        items: [project("project-billing", { name: "Billing examples" })],
        page: { hasMore: false },
      });
    if (url.pathname === "/v1/runs")
      return fulfillJSON(route, {
        items: list.filter(
          (x) =>
            !url.searchParams.has("state") ||
            url.searchParams.get("state") === x.state,
        ),
        page: { hasMore: false },
      });
    return fulfillEmptyPageOrNotFound(route);
  });
  await page.goto("/runs?view=completed");
  const overview = page.getByRole("region", {
    name: "Completed Runs on this page",
  });
  await expect(overview).toContainText("4 runs on this page");
  await expect(overview).toContainText("2m 30s");
  await expect(overview).toContainText(/Workflows\s*3/);
  await expect(overview).toContainText(/Succeeded\s*2/);
  await expect(overview).toContainText(/Cancelled\s*1/);
  await expect(overview).toContainText(/Failed\s*1/);
  const toggle = page.getByRole("button", { name: /Metadata & eval filters/ });
  await expect(page.getByText("Billing examples").first()).toBeVisible();
  expect((await overview.boundingBox())!.y).toBeLessThan(
    (await toggle.boundingBox())!.y,
  );
  await toggle.click();
  await expect(page.getByLabel("Eval name")).toBeHidden();
  const key = page.getByLabel("Label key");
  const add = page.getByRole("button", { name: "Add filter", exact: true });
  await key.fill("team");
  await page.getByLabel("Label value").fill("checkout");
  expect((await key.boundingBox())!.height).toEqual(
    (await add.boundingBox())!.height,
  );
  await add.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(
    page.getByRole("button", { name: "Remove filter team:checkout" }),
  ).toBeVisible();
  await toggle.click();
  await page.getByRole("button", { name: "Evaluation", exact: true }).click();
  await page.getByLabel("Eval ID").fill("sample=01");
  for (const width of [1440, 760, 390, 320]) {
    await page.setViewportSize({ width, height: 1000 });
    const scope = await page
      .getByRole("group", { name: "Run scope" })
      .boundingBox();
    expect(Math.abs((await toggle.boundingBox())!.y - scope!.y)).toBeLessThan(
      3,
    );
    expect(
      await page.evaluate(() => {
        const { scrollWidth, clientWidth } = document.documentElement;
        return scrollWidth <= clientWidth;
      }),
    ).toBe(true);
    await page.screenshot({
      path: testInfo.outputPath("completed-" + width + ".png"),
    });
  }
  await page.getByRole("button", { name: "Apply eval filters" }).click();
  await expect(page).toHaveURL(/label=eval.id%3Dsample%3D01/);
  await expect(page).toHaveURL(/label=team%3Dcheckout/);
  await page
    .getByRole("button", { name: "Remove filter team:checkout" })
    .click();
  await expect(page).not.toHaveURL(/label=team/);
  await page
    .getByRole("group", { name: "State" })
    .getByRole("button", { name: "Failed" })
    .click();
  await expect(overview).toContainText("1 run on this page");
  await expect(overview).toContainText(/Succeeded\s*0/);
  await page.getByRole("button", { name: "Clear metadata filters" }).click();
  await expect(page).toHaveURL(/view=completed&state=failed$/);
});

test("Completed keeps a usable page with unavailable project names and missing timings", async ({
  page,
}) => {
  const projectId = "project-fallback";
  let projectReads = 0;
  await mockAPI(page, async (route, _request, url) => {
    if (url.pathname === "/v1/queue/control")
      return fulfillJSON(route, { paused: false, revision: "0" }, 200, {
        etag: '"0"',
      });
    if (url.pathname === "/v1/projects") {
      projectReads++;
      return fulfillError(route, 500, "internal_error");
    }
    if (url.pathname === "/v1/runs")
      return fulfillJSON(route, {
        page: { hasMore: false },
        items: Array.from({ length: 50 }, (_, i) => ({
          projectId,
          runId: "run-example-" + i,
          workflow: "billing@1",
          state: "succeeded",
          labels: {},
          deletable: false,
          createdAt: "2026-12-13T10:00:00Z",
          updatedAt: "2026-12-13T10:00:48Z",
          ...(i === 0 ? { finishedAt: "2026-12-13T10:00:48Z" } : {}),
        })),
      });
    return fulfillEmptyPageOrNotFound(route);
  });
  const unavailable = page.waitForResponse(
    (r) => new URL(r.url()).pathname === "/v1/projects" && r.status() === 500,
  );
  await page.goto("/runs?view=completed");
  await unavailable;
  await expect(page.getByText(projectId, { exact: true })).toHaveCount(50);
  const summary = page.getByRole("region", {
    name: "Completed Runs on this page",
  });
  await expect(summary).toContainText("1 of 50 timed");
  await expect(summary).toContainText("48s");
  expect(projectReads).toBe(1);
});

test("Spend reconciles the chart and follows model charges into the original Run list", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("contractor.theme", "dark"),
  );
  await page.clock.install();
  let asOf = "2026-12-13T23:59:50Z";
  const reads: URL[] = [];
  await mockAPI(page, async (route, _request, url) => {
    if (url.pathname === "/v1/queue/control")
      return fulfillJSON(route, { paused: false, revision: "0" }, 200, {
        etag: '"0"',
      });
    if (url.pathname === "/v1/runs/run-priced")
      return fulfillJSON(
        route,
        runStatus("run-priced", {
          workflow: "browser-workflow@1",
          state: "succeeded",
          finishedAt: "2026-12-12T10:00:00Z",
        }),
      );
    if (url.pathname === "/v1/workflows/browser-workflow/versions/1")
      return fulfillJSON(route, workflowResource("browser-workflow", "1"));
    if (url.pathname !== "/v1/run-spend")
      return fulfillEmptyPageOrNotFound(route);
    reads.push(url);
    const q = url.searchParams;
    const days = Number(q.get("days"));
    const empty = q.get("scope") === "eval";
    const partial = q.has("projectId");
    const zero = {
      amount: "0",
      count: 0,
      pricedCalls: "0",
      completeAmount: "0",
      partial: 0,
      unavailable: 0,
    };
    const previous = {
      ...zero,
      count: 1,
      amount: "2",
      completeAmount: "2",
      pricedCalls: "1",
    };
    const current = empty
      ? zero
      : {
          ...zero,
          count: 1,
          amount: "3.000000000000000001",
          pricedCalls: "1",
          partial: partial ? 1 : 0,
          completeAmount: partial ? "0" : "3.000000000000000001",
        };
    const driver = {
      key: "browser-workflow",
      name: "browser-workflow",
      current,
      previous,
    };
    const group = q.get("group");
    const promptCache = {
      coverage: "complete",
      inputTokens: "321",
      cachedInputTokens: "214",
      calls: "1",
      hits: "1",
    };
    const usage = {
      promptCache,
      coverage: "complete",
      inputTokens: "321",
      outputTokens: "123",
      totalTokens: "500",
    };
    const row =
      group === "run"
        ? {
            key: "run-priced",
            usage,
            name: driver.name,
            current,
            previous: zero,
            run: {
              workflow: "browser-workflow@1",
              projectName: "Checkout",
              state: "succeeded",
              model: "model-a",
              basis: "reported",
              finishedAt: "2026-12-12T10:00:00Z",
              inputTokens: "321",
              outputTokens: "123",
            },
          }
        : group === "model"
          ? { ...driver, key: "model:model-a", name: "model-a", usage }
          : group === "workflow"
            ? driver
            : { ...driver, key: "project-a", name: "Checkout" };
    return fulfillJSON(route, {
      current,
      previous,
      selection: current,
      failed: zero,
      reported: empty ? null : current.amount,
      estimated: null,
      ...(empty ? {} : { driver, promptCache }),
      asOf,
      daily: Array.from({ length: days }, (_, i) => {
        const date = new Date(asOf);
        date.setUTCDate(date.getUTCDate() + 1 - days + i);
        const day = date.toISOString().slice(0, 10);
        const charged = day === "2026-12-12";
        return {
          day,
          count: charged ? current.count : 0,
          amount: charged ? current.amount : "0",
          previous: charged ? "2" : "0",
          succeeded: charged ? current.amount : "0",
          failed: "0",
          cancelled: "0",
        };
      }),
      projects: empty ? [] : [{ projectId: "project-a", name: "Checkout" }],
      moreProjects: false,
      items: empty ? [] : [row],
      page: { hasMore: false },
    });
  });
  await page.goto("/runs");
  await page
    .getByRole("navigation", { name: "Run views" })
    .getByRole("link", { name: "Spend" })
    .click();
  const panel = page.getByRole("region", { name: "Spend analytics" });
  await expect(panel).toContainText("7 Dec – 13 Dec · 23:59:50 UTC");
  const cache = panel.getByRole("region", { name: "Prompt cache" });
  await expect(cache).toContainText("66.7%");
  await expect(cache).toContainText("107 uncached");
  await cache.getByRole("button", { name: "Calls", exact: true }).click();
  await expect(cache).toContainText("100.0%");
  await cache.getByRole("button", { name: "Input tokens" }).click();
  await cache.screenshot({ path: test.info().outputPath("spend-cache.png") });
  asOf = "2026-12-14T00:00:10Z";
  await page.clock.fastForward(20_001);
  await expect(panel).toContainText("8 Dec – 14 Dec · 00:00:10 UTC");
  await panel.locator(".coverage").click();
  await expect(panel).toContainText("1 Dec – 7 Dec · 00:00:10 UTC");
  await panel.locator(".coverage").click();
  await page.screenshot({
    path: test.info().outputPath("spend-today.png"),
    animations: "disabled",
  });
  await expectRunScope(panel, "Projects");
  await expect(
    panel.getByRole("button", { name: /Total spend/ }),
  ).toContainText("$3.00");
  await expect(
    panel.getByText("Largest increase", { exact: true }).first(),
  ).toBeVisible();
  await panel.getByRole("button", { name: "Previous 7 days" }).click();
  await expect(
    panel.getByRole("button", { name: "Previous 7 days" }),
  ).toHaveAttribute("aria-pressed", "false");
  await panel.getByRole("combobox", { name: "Period" }).selectOption("30");
  await panel.getByRole("button", { name: /12 Dec ·/ }).click();
  await expect(
    panel.getByRole("button", { name: /Clear 12 Dec/ }),
  ).toBeVisible();
  expect(reads.at(-1)?.searchParams.get("value")).toBe("2026-12-12");
  await panel.getByRole("button", { name: "Models", exact: true }).click();
  const model = panel.getByRole("button", { name: /model-a/ });
  await expect(model).toContainText("In 321");
  await expect(model).toContainText("66.7% cached · 1/1 hits");
  await expect(model).toContainText("Out 123");
  await expect(model).toContainText("Total 500");
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(model).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await model.click();
  await expect(
    panel.getByRole("button", { name: /Clear model-a/ }),
  ).toBeVisible();
  expect(reads.at(-1)?.searchParams.get("value")).toBe("model:model-a");
  await panel.getByRole("button", { name: /browser-workflow@1/ }).click();
  await expect(panel.getByText("3.000000000000000001 USD")).toBeVisible();
  await expect(panel.getByText("Model tokens")).toBeVisible();
  await expect(panel.locator(".run-reader")).toContainText("Total 500");
  const source = page.url();
  await panel.getByRole("link", { name: /run-priced/ }).click();
  const pane = page.getByRole("region", { name: "Source Runs", exact: true });
  await expect(pane.getByRole("link", { name: /run-priced/ })).toHaveAttribute(
    "aria-current",
    "true",
  );
  await pane.getByRole("link", { name: "Back to Spend" }).click();
  await expect(page).toHaveURL(source);
  await page.setViewportSize({ width: 390, height: 844 });
  await panel
    .getByRole("combobox", { name: "Project", exact: true })
    .selectOption("project-a");
  await expect(
    panel.getByText("Known spend", { exact: true }).first(),
  ).toBeVisible();
  await expect(
    panel.getByRole("button", { name: /Previous 30 days/ }),
  ).toHaveCount(0);
  await expect(panel.getByText("No fully priced runs")).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await panel
    .getByRole("group", { name: "Run scope" })
    .getByRole("button", { name: "Evals" })
    .click();
  await expect(
    panel.getByText("No finished runs", { exact: true }),
  ).toBeVisible();
  await expectRunScope(panel, "Evals");
  await page.setViewportSize({ width: 320, height: 740 });
  await expectRunScope(panel, "Evals");
  expect(reads.at(-1)?.searchParams.has("projectId")).toBe(false);
});

for (const [theme, width] of [
  ["light", 760],
  ["dark", 1440],
  ["black", 390],
] as const) {
  test(`owner can read all eight options and reply in Inbox at ${width}px in ${theme}`, async ({
    page,
  }) => {
    const runId = "run-report";
    const expiresAt = new Date(Date.now() + 4 * 60000).toISOString();
    const question = {
      question: "Which report should we prepare for the final review?",
      requestId: "choose-report",
      expiresAt,
      options: Array.from(
        { length: 8 },
        (_, i) => `option-${i}-${"word-".repeat(10)}name`,
      ),
    };
    const accepted = {
      requestId: question.requestId,
      acceptedAt: "2026-12-16T12:05:00Z",
    };
    const answers: unknown[] = [];
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(
      (value) => localStorage.setItem("contractor.theme", value),
      theme,
    );
    await mockAPI(page, async (route, request, url) => {
      if (url.pathname === "/v1/queue/control")
        return fulfillJSON(route, { paused: false, revision: "0" }, 200, {
          etag: '"0"',
        });
      if (url.pathname === "/v1/queue") {
        expect(url.searchParams.get("awaiting_input")).toBe("true");
        return fulfillJSON(route, {
          items: answers.length
            ? []
            : [
                {
                  runId,
                  workflow: "review-report@1",
                  state: "running",
                  awaiting_input: true,
                  inputExpiresAt: expiresAt,
                  labels: {},
                  eventCursor: { generation: "events-report", sequence: "1" },
                  createdAt: "2026-12-16T12:00:00Z",
                  updatedAt: "2026-12-16T12:01:00Z",
                },
              ],
          page: { hasMore: false },
        });
      }
      if (url.pathname === "/v1/runs/" + runId + "/input") {
        answers.push(request.postDataJSON());
        return fulfillJSON(route, accepted);
      }
      if (url.pathname === "/v1/runs/" + runId)
        return fulfillJSON(
          route,
          runStatus(runId, {
            workflow: "review-report@1",
            state: "running",
            deletable: false,
            activeStageExecutionId: "report",
            ...(answers.length
              ? { inputAcceptance: accepted }
              : { awaiting_input: true, humanInput: question }),
          }),
        );
      await fulfillEmptyPageOrNotFound(route);
    });
    await page.goto("/");
    await page.getByRole("button", { name: "Answer question" }).click();
    const form = page.getByRole("form", { name: question.question });
    await expect(form.getByRole("radio")).toHaveCount(8);
    await expect(form.getByText(/Reply by/)).toBeVisible();
    await expect(
      form.getByRole("button", { name: "Send answer" }),
    ).toBeDisabled();
    await page.evaluate(() => document.fonts.ready);
    expect(
      await form.evaluate(
        (node) =>
          [node, ...Array.from(node.querySelectorAll("label"))].every(
            (el) => el.scrollWidth <= el.clientWidth + 1,
          ) &&
          document.documentElement.scrollWidth <=
            document.documentElement.clientWidth,
      ),
    ).toBe(true);
    await page.screenshot({
      path: join(tmpdir(), `owner-input-${theme}-${width}.png`),
      animations: "disabled",
    });
    await form.getByRole("radio").last().check();
    await form.getByRole("button", { name: "Send answer" }).click();
    await expect(page.getByText(/Answer accepted/)).toBeVisible();
    await expect(
      page.getByRole("link", { name: /needs an answer/ }),
    ).toHaveCount(0);
    expect(answers).toEqual([
      { requestId: question.requestId, choice: question.options[7] },
    ]);
  });
}
