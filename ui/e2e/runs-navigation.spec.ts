import { ARTIFACT_STORAGE_TIMESTAMPS } from "../src/test/builders";
import { expect, test, type Page } from "@playwright/test";

import {
  runStatus,
  stageContract,
  workflowResource,
} from "../src/test/builders-execution";
import {
  fulfillContent,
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
            state: "running",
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
  await panel.getByRole("combobox", { name: "Run scope" }).selectOption("eval");
  await expect(panel.getByText("No failed runs in this period.")).toBeVisible();
  expect(reads.at(-1)?.searchParams.has("projectId")).toBe(false);
  expect(reads.at(-1)?.searchParams.has("cause")).toBe(false);
});
