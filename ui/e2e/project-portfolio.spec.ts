import { expect, test } from "@playwright/test";
import { audit, project, finding, report } from "../src/test/builders";
import { ownerListResponse } from "../src/test/owner-lists";
import { costFixture } from "../src/test/llm-cost-fixtures";
import {
  mockAPI,
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
  fulfillResponse,
} from "./support/mock-api";

const names = [
  "Invoice Lab",
  "Payment Service",
  "Customer Portal",
  "Northwind Store",
  "Shipping API",
  "Accounts",
  "Ledger Sync",
  "Internal CRM",
  "Project_with_a_single_very_long_unbroken_name_for_the_mobile_list_and_brief_99",
];
const date = (hours: number) =>
  new Date(Date.now() - hours * 3600000).toISOString();
const projects = names.map((name, i) =>
  project("project_" + i, { name, updatedAt: date(i + 1) }),
);
const audits = projects.map((p, i) =>
  audit(
    p.projectId,
    "audit_" + i,
    i === 1 || i === 5
      ? "active"
      : i === 2 || i === 4 || i === 7 || i === 8
        ? "paused"
        : "completed",
    { updatedAt: date(i + 1) },
  ),
);
audits.push(
  audit("project_0", "audit_extra", "paused", { updatedAt: date(30) }),
);
const findings = [8, 4, 6].flatMap((n, i) =>
  Array.from({ length: n }, (_, j) =>
    finding("project_" + i, "finding_" + i + "_" + j, {
      createdAt: date(24 * [3, 1, 7][i]! - j),
    }),
  ),
);

for (const [width, theme] of [
  [1440, "dark"],
  [390, "black"],
  [320, "light"],
] as const) {
  test(
    "Projects portfolio and bounded spend · " + width,
    async ({ page }, info) => {
      await page.setViewportSize({ width, height: 1010 });
      await page.addInitScript(
        (value) => localStorage.setItem("contractor.theme", value),
        theme,
      );
      const loaded: string[] = [];
      await mockAPI(page, async (route, _request, url) => {
        const data = ownerListResponse(url, { projects, audits, findings });
        if (data) return fulfillResponse(route, data);
        if (url.pathname === "/v1/projects/project_0")
          return fulfillJSON(route, projects[0], 200, { ETag: '"1"' });
        if (url.pathname === "/v1/projects")
          return fulfillJSON(route, {
            items: projects,
            page: { hasMore: false },
          });
        if (url.pathname.endsWith("/llm-cost")) {
          const id = url.pathname.split("/")[3]!;
          loaded.push(id);
          if (id !== "project_2")
            return fulfillJSON(route, costFixture("project", id));
        }
        if (url.pathname.endsWith("/report"))
          return fulfillJSON(
            route,
            report(url.pathname.split("/")[3]!, "ready"),
          );
        return fulfillEmptyPageOrNotFound(route);
      });
      await page.goto("/projects");
      const area = page.getByRole("region", { name: "Project portfolio" });
      const costs = area.getByRole("button", { name: /LLM spend/ });
      await expect(costs).toContainText("$341.32");
      await expect(costs).toContainText("7 of 9");
      expect(loaded).toHaveLength(8);
      await expect(area.getByText("Report ready")).toHaveCount(3);
      await expect(area.locator(".pf-report").first()).toHaveAttribute(
        "href",
        "/reports/audit_0",
      );
      const rows = area.locator("a.pf-row");
      await expect(rows).toHaveCount(6);
      await expect(rows.first()).toContainText("Invoice Lab");
      await expect(rows.first()).toContainText("+ 1 paused");
      expect(
        await area.evaluate((node) =>
          [
            node,
            ...Array.from(
              node.querySelectorAll(".pf-row,.pf-report,.pf-stat,.pf-grid"),
            ),
          ].every((e) => e.scrollWidth <= e.clientWidth + 1),
        ),
      ).toBe(true);
      await page.screenshot({
        path: info.outputPath("portfolio.png"),
        fullPage: true,
      });
      await area.getByLabel("Sort projects").selectOption("oldest");
      await expect(rows.first()).toContainText("Customer Portal");
      await area.getByRole("button", { name: "Team brief" }).click();
      const dialog = page.getByRole("dialog", { name: "Team brief" });
      await expect(dialog).toContainText("18 awaiting review");
      await expect(dialog).toContainText("Partial");
      await page.keyboard.press("Escape");
      await costs.click();
      await expect(rows).toHaveCount(9);
      await area.getByText("Load 1 more").click();
      await expect(costs).toContainText("$390.08");
      expect(loaded).toHaveLength(9);
      await expect(rows.last()).toContainText("No price data");
      if (width < 820) {
        await page.getByRole("link", { name: "Project list" }).click();
        await expect(page.getByPlaceholder("Filter projects")).toBeVisible();
        await page.getByRole("link", { name: /← Portfolio/ }).click();
      }
      await expect(rows.first()).toHaveAttribute("href", "/projects/project_0");
      await rows.first().click();
      await expect(page).toHaveURL(/\/projects\/project_0$/);
    },
  );
}
