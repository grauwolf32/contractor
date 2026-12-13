import { test, expect, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import {
  audit,
  project,
  workspace,
  report,
  finding,
  findingSummary,
} from "../src/test/builders";
import { ownerListResponse } from "../src/test/owner-lists";
import {
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  fulfillResponse,
  fulfillError,
  mockAPI,
  authSession,
} from "./support/mock-api";

async function setup(page: Page, fail = false) {
  const projects = [
    project("project_shop", { name: "Checkout" }),
    project("project_catalog", { name: "Catalog" }),
  ];
  const audits = ["Cart totals", "Invoice summary", "Catalog overview"].map(
    (name, i) => {
      const updatedAt = new Date(
        Date.now() - (i === 2 ? 10 : i) * 86400000,
      ).toISOString();
      return audit(
        projects[i === 2 ? 1 : 0]!.projectId,
        "audit_" + i,
        "completed",
        {
          scope: { objective: name },
          updatedAt,
          finishedAt: updatedAt,
          createdAt: updatedAt,
        },
      );
    },
  );
  const reports: string[] = [];
  await mockAPI(
    page,
    async (route, req, url) => {
      const owner = ownerListResponse(url, { projects, audits });
      if (owner) return fulfillResponse(route, owner);
      if (url.pathname === "/v1/projects")
        return fulfillJSON(route, {
          items: projects,
          page: { hasMore: false },
        });
      const p = projects.find(
        (p) => url.pathname === "/v1/projects/" + p.projectId,
      );
      if (p) return fulfillJSON(route, p, 200, { ETag: '"1"' });
      const a = audits.find((a) => a.auditId === url.pathname.split("/")[3]);
      if (!a) return fulfillEmptyPageOrNotFound(route);
      const old = a.auditId === "audit_2";
      if (url.pathname.endsWith("/report")) {
        reports.push(a.auditId);
        return fulfillJSON(
          route,
          report(a.auditId, "ready", {
            summary: "The retained summary for " + a.auditId,
          }),
        );
      }
      if (url.pathname.endsWith("/workspace"))
        return fulfillJSON(
          route,
          workspace(a, {
            findings: old ? 1 : 2,
            gaps: old ? 0 : 1,
            needsReviewFindings: 1,
          }),
        );
      if (url.pathname.endsWith("/findings")) {
        const more = url.searchParams.has("cursor");
        if (fail && old) return fulfillError(route, 500, "internal_error");
        if (!more)
          expect(url.searchParams.get("auditRevision")).toBe(
            String(a.revision),
          );
        else expect(url.searchParams.get("auditRevision")).toBeNull();
        const item = more
          ? finding(a.projectId, "finding_confirmed", {
              state: "confirmed",
              analystVerdict: "true_positive",
              analystSeverity: "medium",
            })
          : finding(a.projectId, "finding_pending");
        return fulfillJSON(route, {
          items: [findingSummary(item)],
          page:
            old || more
              ? { hasMore: false }
              : { hasMore: true, nextCursor: "next" },
          auditRevision: a.revision,
          projectRevision: 1,
          asOf: a.updatedAt,
        });
      }
      if (url.pathname === "/v1/audits/" + a.auditId)
        return fulfillJSON(route, a, 200, { ETag: '"1"' });
      return fulfillEmptyPageOrNotFound(route);
    },
    { session: authSession("owner", ["user"]) },
  );
  return {
    reports,
    restore() {
      fail = false;
    },
  };
}
for (const [width, theme] of [
  [1440, "dark"],
  [1024, "light"],
  [390, "black"],
  [320, "dark"],
] as const) {
  test(
    "Reports overview and source brief · " + width + " " + theme,
    async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.addInitScript(
        (t) => localStorage.setItem("contractor.theme", t),
        theme,
      );
      await setup(page);
      await page.goto("/reports");
      const tiles = page.locator(".rp-tiles button b");
      await expect(tiles).toHaveText(["3", "2", "1", "2"]);
      await expect(page.locator(".rp-legend b")).toHaveText([
        "0",
        "0",
        "1",
        "0",
      ]);
      await page.getByLabel("Sort projects").selectOption("name");
      await expect(page.locator(".rp-project b").first()).toHaveText("Catalog");
      await page.getByRole("button", { name: /Coverage gaps/ }).click();
      await expect(page.locator(".rp-project b")).toHaveText(["Checkout"]);
      await page.getByRole("button", { name: /Checkout.*Cart totals/ }).click();
      await expect(tiles).toHaveText(["2", "1", "1", "2"]);
      await page.getByRole("button", { name: "Executive brief" }).click();
      const dialog = page.getByRole("dialog");
      await expect(dialog.locator("a")).toHaveCount(2);
      await expect(dialog).not.toContainText("Catalog");
      const download = page.waitForEvent("download");
      await dialog.getByRole("button", { name: "Download" }).click();
      const file = await download;
      expect(file.suggestedFilename()).toBe("executive-brief.md");
      const markdown = await readFile(await file.path(), "utf8");
      expect(markdown).toContain(
        "1 awaiting review · 1 confirmed · 2 coverage gaps",
      );
      expect(markdown).toContain("/reports/audit_0");
      expect(markdown).not.toContain("Catalog");
      await page.keyboard.press("Escape");
      await page.locator(".rp-table a").first().click();
      await expect(
        page.getByText("The retained summary for audit_0", { exact: true }),
      ).toBeVisible();
      await page.getByRole("button", { name: "Executive brief" }).click();
      await expect(dialog.locator("a")).toHaveCount(1);
      await page.getByRole("button", { name: "Close brief" }).click();
      await expect(
        page.getByRole("button", { name: "Download summary" }),
      ).toBeVisible();
      await page.getByRole("link", { name: "Overview", exact: true }).click();
      await expect(
        page.getByRole("heading", { name: "Checkout", exact: true }),
      ).toBeVisible();
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
    },
  );
}
test("Filters report availability by date before reading content and recovers partial analyst data", async ({
  page,
}) => {
  const control = await setup(page, true);
  await page.goto("/reports?days=7");
  const tiles = page.locator(".rp-tiles button b");
  await expect(tiles).toHaveText(["2", "1", "1", "2"]);
  expect(control.reports).not.toContain("audit_2");
  await page.getByLabel("Period").selectOption("30");
  await expect(tiles).toHaveText(["3", "1+", "1+", "2"]);
  await expect(
    page.getByText(/Incomplete data for 1 of 3 reports/),
  ).toBeVisible();
  control.restore();
  await page.getByRole("button", { name: "Retry totals" }).click();
  await expect(tiles).toHaveText(["3", "2", "1", "2"]);
  await page.getByLabel("Search reports").fill("invoice");
  await expect(page.locator(".ui-row")).toHaveCount(1);
  await page.reload();
  await expect(page.getByLabel("Search reports")).toHaveValue("invoice");
  await expect(page.locator(".ui-row")).toHaveCount(1);
});
