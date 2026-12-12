import { expect, test } from "@playwright/test";
import { audit as auditBuilder } from "../src/test/builders";
import {
  RESEARCH_AUDIT,
  RESEARCH_PROJECT,
  researchFixture,
} from "../src/test/audit-research-fixtures";
import {
  authSession,
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
} from "./support/mock-api";
import { installResearchAPI } from "./support/research-api";

for (const state of ["active", "draft"] as const) {
  test(`opening Scope preserves the ${state} research objective`, async ({
    page,
  }) => {
    const { audit } = await installResearchAPI(page, state);
    audit.state = state;
    const scope = {
      objective: "Review the uploaded documents and their references. ".repeat(
        4,
      ),
      target: "collection-" + "a".repeat(80),
      authorizationScope: "Only the selected collection is in scope. ".repeat(
        6,
      ),
    };
    audit.scope = scope;
    await page.goto(
      state === "draft"
        ? `/projects/${RESEARCH_PROJECT}/audits/${RESEARCH_AUDIT}`
        : `/checks?check=${RESEARCH_AUDIT}`,
    );
    const card = page.getByRole("region", { name: "Research objective" });
    const objective = card.getByText(scope.objective.trim(), {
      exact: true,
    });
    const details = card.locator("details");
    const summary = details.locator("summary");
    await expect(details).toHaveJSProperty("open", state === "draft");
    if (state === "draft") await summary.click();
    for (const width of [1440, 1024, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      const closed = await objective.boundingBox();
      expect(closed).not.toBeNull();
      await summary.focus();
      await summary.press("Enter");
      await expect(details).toHaveJSProperty("open", true);
      await expect(
        card.getByText(scope.authorizationScope.trim()),
      ).toBeVisible();
      expect(await objective.boundingBox()).toEqual(closed);
      const target = card.locator(".ui-caption");
      expect((await summary.boundingBox())!.y).toBeGreaterThanOrEqual(
        await target.evaluate((node) => node.getBoundingClientRect().bottom),
      );
      expect(
        await card.evaluate((node) => node.scrollWidth <= node.clientWidth),
      ).toBe(true);
      await summary.press("Enter");
      await expect(details).toHaveJSProperty("open", false);
    }
  });
}

test("the check outcome and long timeline titles fit narrow screens", async ({
  page,
}) => {
  const { tasks } = await installResearchAPI(page, "active");
  const title = "Collection_" + "a".repeat(90);
  for (const task of tasks) {
    if (task.hypothesis_snapshot) task.hypothesis_snapshot.statement = title;
    else task.document.objective = title;
  }
  await page.goto(`/checks?check=${RESEARCH_AUDIT}`);
  const summary = page.getByRole("region", { name: "Check outcome" });
  await expect(
    page.getByRole("heading", { name: title }).first(),
  ).toBeVisible();
  await summary.getByRole("button", { name: "Team brief" }).click();
  await expect(
    summary.getByRole("button", { name: "Copy brief" }),
  ).toBeVisible();
  for (const width of [320, 390, 820, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    expect(
      await summary.evaluate((node) => node.scrollWidth - node.clientWidth),
    ).toBeLessThanOrEqual(1);
  }
  await summary.getByRole("link", { name: "Review issues" }).click();
  await expect(page).toHaveURL(/findings/);
});

test("an off-page selected Task receives its final collected result", async ({
  page,
}) => {
  const fixture = researchFixture("active");
  const collected = fixture.tasks[0]!;
  const ready = { ...collected, state: "ready" as const };
  delete ready.result;
  let settled = false;
  let selectedReads = 0;
  await page.clock.install();
  await mockAPI(page, async (route, request, url) => {
    if (url.pathname === `/v1/audits/${RESEARCH_AUDIT}/tasks`) {
      await fulfillJSON(route, {
        items: fixture.tasks.slice(1),
        page: { hasMore: false },
      });
      return;
    }
    if (
      url.pathname ===
      `/v1/audits/${RESEARCH_AUDIT}/tasks/${collected.document.task_id}`
    ) {
      selectedReads++;
      await fulfillJSON(route, settled ? collected : ready);
      return;
    }
    const response = await fixture.respond(
      new Request(url, { method: request.method() }),
    );
    if (!response) return fulfillEmptyPageOrNotFound(route);
    const headers: Record<string, string> = {};
    response.headers.forEach((value, name) => {
      headers[name] = value;
    });
    await fulfillJSON(route, await response.json(), response.status, headers);
  });
  await page.goto(
    `/projects/${RESEARCH_PROJECT}/audits/${RESEARCH_AUDIT}/work?task=${collected.document.task_id}`,
  );
  const detail = page.locator(".research-task-detail");
  await expect(detail.getByText("No accepted conclusion yet.")).toBeVisible();
  expect(selectedReads).toBe(1);
  settled = true;
  Object.assign(fixture.audit, {
    state: "completed",
    revision: fixture.audit.revision + 1,
    outstandingRunCount: 0,
    collectionPending: false,
  });
  await page.clock.fastForward(5000);
  await expect(
    page.getByRole("button", { name: "Read saved result" }),
  ).toBeVisible();
  await expect(
    detail.getByText("No accepted conclusion yet."),
  ).not.toBeVisible();
  expect(selectedReads).toBeGreaterThan(1);
});

test("studio live shows common coordination and links to retained tasks", async ({
  page,
}) => {
  const audit = auditBuilder("project_studio", "audit_studio", "completed", {
    taskCount: 7,
  });
  const mutations: string[] = [];
  await mockAPI(
    page,
    async (route, request, url) => {
      if (request.method() !== "GET") mutations.push(request.method());
      await fulfillJSON(
        route,
        url.pathname === "/v1/audits/audit_studio"
          ? audit
          : { items: [], page: { hasMore: false } },
        200,
        { ETag: `"${audit.revision}"` },
      );
    },
    { session: authSession("owner", ["user"]) },
  );
  await page.goto("/catalog/studio?audit=audit_studio");
  await expect(page.getByText("Accepted tasks", { exact: true })).toBeVisible();
  await expect(page.getByText("7", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Open tasks and saved results" }),
  ).toHaveAttribute("href", "/projects/project_studio/audits/audit_studio");
  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate((theme) => {
      document.documentElement.dataset.theme = theme;
    }, theme);
    for (const width of [1440, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
    }
  }
  expect(mutations).toEqual([]);
});
