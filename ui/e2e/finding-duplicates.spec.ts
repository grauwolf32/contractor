import { expect, test } from "@playwright/test";
import {
  conforming,
  finding,
  findingSummary,
  project,
} from "../src/test/builders";
import { ownerListResponse } from "../src/test/owner-lists";
import {
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
  mockAPI,
} from "./support/mock-api";

for (const width of [390, 1440]) {
  for (const theme of ["light", "dark", "black"]) {
    test(`duplicate review at ${width}px in ${theme}`, async ({ page }) => {
      await page.setViewportSize({ width, height: 1000 });
      await page.addInitScript(
        (value) => localStorage.setItem("contractor.theme", value),
        theme,
      );
      const owner = project("project-duplicates");
      const current = ["finding-a", "finding-b", "finding-c"].map((id) =>
        finding(
          owner.projectId,
          id,
          {},
          {
            title: `Open redirect through destination parameter ${id}`,
            description:
              "The supplied destination is copied to the redirect response. Each check retains its own request and response.",
            locations: [{ url: "https://app.test/return", method: "GET" }],
          },
        ),
      );
      let writes = 0;
      await mockAPI(page, async (route, request, url) => {
        if (url.pathname.endsWith("/duplicate-review")) {
          expect(request.method()).toBe("POST");
          expect(request.postDataJSON().findings).toHaveLength(3);
          const members = current.map((item) => ({
            findingId: item.findingId,
            revision: item.revision,
            title: item.title,
            description: item.claim!.description,
            subject: null,
            locations: item.claim!.locations!,
            truncated: false,
            standardRefs: [],
          }));
          return fulfillJSON(
            route,
            conforming("FindingDuplicateReviewResult", {
              projectRevision: 1,
              selectedCount: 3,
              groups: [
                {
                  members,
                  pairs: members.slice(1).map((item) => ({
                    leftId: "finding-a",
                    rightId: item.findingId,
                    reasons: [
                      "Same HTTP path: https://app.test/return",
                      "Shared title terms: redirect, destination, parameter",
                    ],
                  })),
                },
              ],
            }),
          );
        }
        if (url.pathname.endsWith("/findings/duplicates")) {
          writes++;
          const body = request.postDataJSON();
          expect(body.members).toHaveLength(2);
          expect(body.rationale).toBe("Same destination validation failure.");
          expect(request.headers()["idempotency-key"]).toBeTruthy();
          for (const member of body.members) {
            const item = current.find(
              (item) => item.findingId === member.findingId,
            )!;
            Object.assign(item, {
              state: "duplicate",
              analystVerdict: "duplicate",
              duplicateTargetId: body.target.findingId,
              revision: member.revision + 1,
            });
          }
          return fulfillJSON(route, {
            target: body.target,
            members: body.members.map(
              (item: { findingId: string; revision: number }) => ({
                ...item,
                revision: item.revision + 1,
              }),
            ),
            replayed: false,
          });
        }
        if (url.pathname === `/v1/projects/${owner.projectId}/findings`)
          return fulfillJSON(route, {
            projectRevision: 1,
            items: current.map(findingSummary),
            page: { hasMore: false },
          });
        if (url.pathname === "/v1/projects")
          return fulfillJSON(route, {
            items: [owner],
            page: { hasMore: false },
          });
        if (url.pathname === `/v1/projects/${owner.projectId}`)
          return fulfillJSON(route, owner, 200, { ETag: '"1"' });
        const response = ownerListResponse(url, {
          projects: [owner],
          findings: current,
          audits: [],
        });
        return response
          ? fulfillJSON(route, await response.json())
          : fulfillEmptyPageOrNotFound(route);
      });
      await page.goto(`/projects/${owner.projectId}/findings`);
      await page
        .getByRole("button", { name: "Review duplicates", exact: true })
        .click();
      await page
        .getByRole("button", { name: "Find possible duplicates", exact: true })
        .click();
      await expect(
        page.getByText("Same HTTP path: https://app.test/return"),
      ).toBeVisible();
      const group = page.getByRole("group", {
        name: "Possible duplicates · 3 findings",
        exact: true,
      });
      await group
        .getByRole("textbox")
        .fill("Same destination validation failure.");
      await group.scrollIntoViewIfNeeded();
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= window.innerWidth,
        ),
      ).toBe(true);
      await page.screenshot({
        path: test.info().outputPath(`duplicates-${theme}-${width}.png`),
        fullPage: true,
      });
      await group
        .getByRole("button", { name: "Mark 2 as duplicates", exact: true })
        .click();
      await expect(page.getByText(/Saved 2 duplicate decisions/)).toBeVisible();
      await expect(page.getByText(/1 selected of 1 loaded/)).toBeVisible();
      await page
        .getByRole("button", { name: "Close duplicate review", exact: true })
        .click();
      await expect(
        page.getByRole("button", { name: "Review duplicates", exact: true }),
      ).toBeDisabled();
      expect(writes).toBe(1);
    });
  }
}
