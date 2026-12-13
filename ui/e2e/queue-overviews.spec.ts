import { expect, test } from "@playwright/test";
import { audit, finding, project, workspace } from "../src/test/builders";
import { ownerListResponse } from "../src/test/owner-lists";
import {
  mockAPI,
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
  fulfillResponse,
} from "./support/mock-api";

const projects = [
  project("project_a", { name: "Ledger" }),
  project("project_b", {
    name: "Customer_Experience_and_Operations_Group_International_Archive",
  }),
];
const audits = [
  audit("project_a", "audit_a", "paused"),
  audit("project_b", "audit_b", "completed"),
];
const findings = projects.map((p, i) =>
  finding(
    p.projectId,
    "finding_" + i,
    {
      createdAt: new Date(Date.now() - (i ? 32 : 8) * 86400000).toISOString(),
    },
    { title: "Quarterly totals " + i, description: "Quarterly report review." },
  ),
);

findings.push(
  finding(
    "project_a",
    "finding_note",
    {},
    {
      title: "Reference note",
      severity_suggestion: "informational",
    },
  ),
  finding(
    "project_b",
    "finding_not_issue",
    {
      state: "rejected",
      analystVerdict: "false_positive",
    },
    { title: "Reviewed note", severity_suggestion: "informational" },
  ),
  finding(
    "project_b",
    "finding_context",
    { state: "needs-evidence", analystVerdict: "needs_evidence" },
    { title: "Missing context", severity_suggestion: "informational" },
  ),
  finding(
    "project_b",
    "finding_duplicate",
    {
      state: "duplicate",
      analystVerdict: "duplicate",
      duplicateTargetId: "finding_1",
    },
    { title: "Repeated entry" },
  ),
);

for (const [width, theme] of [
  [1440, "dark"],
  [821, "light"],
  [390, "black"],
  [320, "light"],
] as const) {
  test(
    "Issues and Checks overviews preserve context · " + width,
    async ({ page }, info) => {
      await page.setViewportSize({ width, height: 900 });
      await page.addInitScript(
        (value) => localStorage.setItem("contractor.theme", value),
        theme,
      );
      await mockAPI(page, async (route, _request, url) => {
        const owner = ownerListResponse(url, { projects, audits, findings });
        if (owner) return fulfillResponse(route, owner);
        if (url.pathname === "/v1/projects")
          return fulfillJSON(route, {
            items: projects,
            page: { hasMore: false },
          });
        const row = audits.find(
          (a) => url.pathname === "/v1/audits/" + a.auditId + "/workspace",
        );
        if (row) return fulfillJSON(route, workspace(row));
        return fulfillEmptyPageOrNotFound(route);
      });
      for (const section of ["Issues", "Checks"]) {
        const issues = section === "Issues";
        const path = issues ? "/issues" : "/checks";
        await page.goto(path);
        const views = page.getByRole("navigation", {
          name: section + " views",
        });
        const analytics = issues ? "Review analytics" : "Efficiency";
        await expect(views.getByRole("link")).toHaveText([
          "Overview",
          analytics,
        ]);
        const header = page
          .locator(".ui-list-pane-header")
          .filter({ has: views });
        const action = header.getByRole("link", { name: "Start a check" });
        if (!issues) await expect(action).toBeVisible();
        const layout = await header.evaluate((el) => {
          const title = el.querySelector("h1")!.getBoundingClientRect();
          const cta = el
            .querySelector(".ui-list-pane-actions")
            ?.getBoundingClientRect();
          const [overview, analytics] = Array.from(
            el.querySelectorAll("nav a"),
            (a) => a.getBoundingClientRect(),
          );
          return {
            sameRow:
              overview!.top === analytics!.top &&
              overview!.right < analytics!.left,
            below: overview!.top >= Math.max(title.bottom, cta?.bottom ?? 0),
            aligned: !cta || (cta.top < title.bottom && cta.left > title.right),
            fits: el.scrollWidth <= el.clientWidth + 1,
          };
        });
        expect(layout).toEqual({
          sameRow: true,
          below: true,
          aligned: true,
          fits: true,
        });
        await header.screenshot({
          path: info.outputPath(section + "-header.png"),
        });
        if (width <= 820)
          await page
            .getByRole("link", { name: "Overview", exact: true })
            .click();
        const pane = page.getByRole("region", { name: section + " overview" });
        const metric = pane.getByRole("button", {
          name: issues ? /^Needs review / : /^In progress /,
        });
        await expect(metric).toContainText(
          issues ? "2 aged 7+ days" : "1 paused",
        );
        await expect(pane.locator(".pf-entry")).toHaveCount(2);
        if (issues)
          await expect(pane.locator(".pf-entry").first()).toContainText(
            "Quarterly totals 1",
          );
        expect(
          await pane.evaluate((node) =>
            [
              node,
              ...Array.from(
                node.querySelectorAll(
                  ".pf-panel,.pf-top,.pf-stat,.pf-grid,.pf-entry,.issues-ratings button,.issues-included,.issues-included button",
                ),
              ),
            ].every((e) => e.scrollWidth <= e.clientWidth + 1),
          ),
        ).toBe(true);
        await page.screenshot({
          path: info.outputPath(section + ".png"),
          fullPage: true,
        });
        await pane.getByRole("button", { name: "Team brief" }).click();
        await expect(
          page.getByRole("dialog", { name: "Team brief" }),
        ).toContainText(issues ? "AI suggested severity" : "Check status");
        if (issues) {
          const brief = page.getByRole("dialog", { name: "Team brief" });
          for (const text of [
            "Needs review · 2",
            "Needs evidence · 1",
            "Confirmed · 0",
            "Informational (unreviewed) · 1",
            "Not an issue · 1",
            "Duplicate · 1",
            "All issues · 6",
          ]) {
            await expect(brief).toContainText(text);
          }
        }
        await page.keyboard.press("Escape");
        if (issues) {
          const included = pane.getByRole("group", { name: "Also in total" });
          await expect(
            pane.getByRole("button", { name: /^All issues 6 / }),
          ).toBeVisible();
          await expect(
            included.getByRole("button", { name: "Not an issue 1" }),
          ).toBeVisible();
          await expect(
            included.getByRole("button", { name: "Duplicate 1" }),
          ).toBeVisible();
          await included
            .getByRole("button", { name: /^Informational .* 1$/ })
            .click();
          await expect(page).toHaveURL(/state=info-only/);
          await expect(pane.locator(".pf-entry")).toHaveCount(1);
          await expect(pane.locator(".pf-entry")).toContainText(
            "Reference note",
          );
          await expect(pane.locator(".pf-entry")).toHaveAttribute(
            "href",
            "/issues/project_a/finding_note?state=info-only",
          );
          const group = pane.getByRole("region", {
            name: "AI suggested severity",
          });
          await group.getByRole("button", { name: /^High/ }).click();
          await expect(page).toHaveURL(/rating=high/);
          await group.getByRole("button", { name: /^High/ }).click();
          await expect(page).not.toHaveURL(/rating=high/);
        } else await metric.click();
        await pane.getByRole("button", { name: "Filter by Ledger" }).click();
        await expect(pane.locator(".pf-entry")).toHaveCount(1);
        await expect(pane.locator(".pf-entry")).toHaveAttribute(
          "href",
          issues
            ? "/issues/project_a/finding_0?project=project_a"
            : "/checks?state=running&project=project_a&check=audit_a",
        );
        if (width <= 820) {
          await pane.getByRole("link", { name: /Back to/ }).click();
          await expect(
            page.getByRole("link", { name: "Overview", exact: true }),
          ).toBeVisible();
          await expect(page).toHaveURL(
            new RegExp(
              path +
                "[?]" +
                (issues ? "" : "state=running&") +
                "project=project_a$",
            ),
          );
        }
        await expect(
          views.getByRole("link", { name: analytics }),
        ).toHaveAttribute(
          "href",
          path +
            "?view=" +
            (issues ? "review" : "efficiency") +
            "&projectId=project_a",
        );
        await expect(
          views.getByRole("link", { name: "Overview" }),
        ).toHaveAttribute("href", /project=project_a.*summary=1/);
      }
    },
  );
}
