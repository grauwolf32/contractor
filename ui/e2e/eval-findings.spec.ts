import { expect, test } from "@playwright/test";
import { finding, findingSource, findingSummary } from "../src/test/builders";
import {
  mockAPI,
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
} from "./support/mock-api";

for (const width of [390, 1440]) {
  for (const theme of ["light", "dark", "black"]) {
    test(`evaluation observations at ${width}px in ${theme}`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 970 });
      await page.addInitScript(
        (value) => localStorage.setItem("contractor.theme", value),
        theme,
      );
      const item = finding(
        "project-" + "a".repeat(32),
        "finding-eval",
        {},
        { title: "Review the selected record" },
      );
      const source = findingSource(
        item,
        { receiptId: "second-receipt" },
        {
          title: "Second sample",
          description: "This observation was retained independently.",
        },
      );
      await mockAPI(page, async (route, _, url) => {
        if (url.pathname === "/v1/findings") {
          const evaluation = {
            receiptId: source.receiptId,
            observedAt: source.createdAt,
            managed: false,
            evalId: "source-scan-" + "a".repeat(45),
            variant: "candidate",
            caseId: "example",
            sample: "2",
          };
          return fulfillJSON(route, {
            items:
              url.searchParams.get("scope") === "eval"
                ? [{ ...findingSummary(item), evaluation }]
                : [],
            page: { hasMore: false },
          });
        }
        if (url.pathname.endsWith("/finding-sources/second-receipt"))
          return fulfillJSON(route, source);
        return fulfillEmptyPageOrNotFound(route);
      });
      await page.goto("/evals/findings");
      await expect(
        page.getByRole("link", { name: "Review the selected record" }),
      ).toHaveAttribute(
        "href",
        "/issues/" + item.projectId + "/" + item.findingId,
      );
      await page.getByLabel("Sample", { exact: true }).fill("2");
      await page.getByRole("button", { name: "Apply", exact: true }).click();
      await expect(page).toHaveURL(/sample=2/);
      await page.getByRole("button", { name: "View observation" }).click();
      await expect(
        page.getByRole("heading", { name: "Second sample" }),
      ).toBeVisible();
      await expect(
        page.getByText("This observation was retained independently."),
      ).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      expect(
        await page
          .locator(".eval-sheet")
          .evaluate((e) => e.scrollWidth - e.clientWidth),
      ).toBeLessThanOrEqual(1);
    });
  }
}
