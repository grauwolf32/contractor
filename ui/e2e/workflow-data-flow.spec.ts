import { expect, test } from "@playwright/test";
import { flowFixture } from "../src/routes/workflows/flow-fixture.test-support";
import { workflowSummary } from "../src/test/builders-execution";
import {
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
} from "./support/mock-api";

for (const width of [390, 1440])
  for (const theme of ["light", "dark", "black"]) {
    test(`Workflow material flow ${width} ${theme}`, async ({ page }) => {
      await page.setViewportSize({ width, height: 960 });
      await page.addInitScript(
        (value) => localStorage.setItem("contractor.theme", value),
        theme,
      );
      const reads: string[] = [];
      await mockAPI(page, async (route, request, url) => {
        expect(request.method()).toBe("GET");
        reads.push(url.pathname);
        if (url.pathname === "/v1/workflows")
          return fulfillJSON(route, {
            items: ["1", "2"].map((v) => workflowSummary(flowFixture(v))),
            page: { hasMore: false },
          });
        for (const version of ["1", "2"]) {
          if (url.pathname === "/v1/workflows/timetable/versions/" + version)
            return fulfillJSON(route, flowFixture(version));
        }
        return fulfillEmptyPageOrNotFound(route);
      });
      await page.goto("/catalog/workflows/timetable/1");
      const toggle = page.getByText(
        "Agents, execution settings and transitions",
      );
      await expect(toggle).toBeVisible();
      const before = [...reads];
      await toggle.click();
      await expect(page.getByText("inputs/source → original")).toBeVisible();
      const measure = page
        .locator(".workflow-stage summary")
        .filter({ hasText: "measure" })
        .first();
      await measure.focus();
      await page.keyboard.press("Enter");
      await expect(page.getByText("review → outputs/published")).toBeVisible();
      await expect(page.getByText("journal", { exact: true })).toHaveCount(2);
      expect(
        await page
          .locator(".workflow-stage-body")
          .evaluateAll((nodes) =>
            nodes.every((el) => el.scrollWidth <= el.clientWidth + 1),
          ),
      ).toBe(true);
      expect(reads).toEqual(before);
      await page.goto("/catalog/workflows/timetable/2");
      await toggle.click();
      await expect(
        page.getByText(/defaults to materials/).first(),
      ).toBeVisible();
      await expect(page.getByText("journal", { exact: true })).toHaveCount(0);
    });
  }
