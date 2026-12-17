import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { test, expect } from "@playwright/test";
import {
  assertionProfileFixture,
  draftAudit,
  profileFixture,
  modelPreviewFixture,
  materialFixture,
  projectFixture,
  sourceZip,
  openapiYaml,
} from "../src/routes/checks/start/test-fixtures";
import {
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
  mockAPI,
} from "./support/mock-api";

for (const theme of ["light", "dark", "black"])
  for (const width of [1440, 390]) {
    test(`New check keeps its compact current-contract composer at ${width}px in ${theme}`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 1000 });
      await page.addInitScript(
        (t) => localStorage.setItem("contractor.theme", t),
        theme,
      );
      const profiles = [
        assertionProfileFixture(),
        profileFixture("owasp-top10-2025-source-risk"),
        profileFixture("owasp-asvs-5-0-l1-source-review"),
        profileFixture("openapi-operation-trace", {
          inputs: {
            source: { required: true, media_types: ["application/zip"] },
            openapi: { required: true, media_types: ["application/yaml"] },
          },
        }),
      ];
      const mutations: string[] = [];
      await mockAPI(page, async (route, request, url) => {
        if (request.method() !== "GET") mutations.push(url.pathname);
        if (url.pathname === "/v1/projects/project_shop/model-selection")
          return fulfillJSON(route, modelPreviewFixture());
        if (url.pathname === "/v1/projects/project_shop")
          return fulfillJSON(route, projectFixture(), 200, {
            ETag: `"${projectFixture().revision}"`,
          });
        if (url.pathname === "/v1/audit-profiles")
          return fulfillJSON(route, {
            items: profiles,
            page: { hasMore: false },
          });
        const profile = profiles.find(
          (p) => url.pathname === `/v1/audit-profiles/${p.ref.name}/versions/1`,
        );
        if (profile)
          return fulfillJSON(route, profile, 200, {
            ETag: `"${profile.ref.digest}"`,
          });
        if (url.pathname === "/v1/projects/project_shop/artifacts")
          return fulfillJSON(route, {
            items: [sourceZip, openapiYaml],
            page: { hasMore: false },
          });
        return fulfillEmptyPageOrNotFound(route);
      });
      if (width === 390 && theme === "dark") {
        await page.goto("/checks/new?project=project_shop");
        const picker = page.locator(".start-type-picker");
        const setup = page.getByRole("region", { name: "Set up the check" });
        await expect(picker.locator(".ui-row-control").first()).toBeAttached();
        await expect(picker).toHaveJSProperty("open", false);
        await expect(setup).toBeInViewport();
        await picker.locator("summary").click();
        await picker.locator(".ui-row-control").last().click();
        await expect(picker).toHaveJSProperty("open", false);
        await expect(picker.locator("summary")).toBeInViewport();
        await expect(setup).toBeInViewport();
      }
      await page.goto("/checks/new?project=project_shop&type=source-checklist");
      await expect(
        page.getByRole("heading", {
          name: "Custom source checklist",
          exact: true,
        }),
      ).toBeVisible();
      await expect(
        page.getByRole("heading", { name: "Scope", exact: true }),
      ).toHaveCount(0);
      await page
        .getByRole("button", { name: "Write a checklist", exact: true })
        .click();
      await expect(
        page.getByRole("textbox", { name: "Check 1", exact: true }),
      ).toHaveValue("");
      await expect(
        page.getByRole("textbox", { name: "Check 2", exact: true }),
      ).toHaveCount(0);
      await page
        .getByRole("textbox", { name: "Check 1", exact: true })
        .fill("A user can read a different project's export");
      await page
        .getByRole("textbox", { name: "Why check these?", exact: true })
        .fill("Exports contain private data");
      await page
        .getByRole("button", { name: "Add check", exact: true })
        .click();
      await expect(
        page.getByRole("button", {
          name: "Save and attach checklist",
          exact: true,
        }),
      ).toBeDisabled();
      await page
        .getByRole("button", { name: "Remove check 2", exact: true })
        .click();
      await expect(
        page.getByRole("button", {
          name: "Save and attach checklist",
          exact: true,
        }),
      ).toBeEnabled();
      await expect(
        page.getByRole("button", { name: "Start check", exact: true }),
      ).toBeDisabled();
      expect(mutations).toEqual([]);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      if (process.env.CONTRACTOR_UI_POLISH_CAPTURE_DIR) {
        await mkdir(process.env.CONTRACTOR_UI_POLISH_CAPTURE_DIR, {
          recursive: true,
        });
        await page.evaluate(() => window.scrollTo(0, 0));
        await page.screenshot({
          path: join(
            process.env.CONTRACTOR_UI_POLISH_CAPTURE_DIR,
            `new-check-${theme}-${width}.png`,
          ),
          fullPage: true,
        });
      }
    });
  }

for (const theme of ["light", "dark", "black"]) {
  test(`repeat preserves a historical input through revision changes in ${theme}`, async ({
    page,
  }) => {
    const profile = profileFixture("project-discovery");
    const previous = draftAudit(profile, {
      auditId: "audit_original",
      state: "completed",
      inputs: {
        source: { ref: sourceZip.artifact, digest: profile.ref.digest },
      },
      scope: { objective: "Summarize the project" },
    });
    const latest = {
      ...sourceZip,
      artifact: { ...sourceZip.artifact, revision: "shop-source-r2" },
    };
    const writes: string[] = [];
    await page.addInitScript(
      (t) => localStorage.setItem("contractor.theme", t),
      theme,
    );
    await mockAPI(page, async (route, request, url) => {
      if (request.method() !== "GET") writes.push(url.pathname);
      switch (url.pathname) {
        case "/v1/projects/project_shop/model-selection":
          return fulfillJSON(route, modelPreviewFixture());
        case "/v1/projects/project_shop":
          return fulfillJSON(route, projectFixture(), 200, {
            ETag: `"${projectFixture().revision}"`,
          });
        case "/v1/audits/audit_original":
          return fulfillJSON(route, previous, 200, {
            ETag: `"${previous.revision}"`,
          });
        case "/v1/audit-profiles/project-discovery/versions/1":
          return fulfillJSON(route, profile, 200, {
            ETag: `"${profile.ref.digest}"`,
          });
        case "/v1/projects/project_shop/artifacts":
          return fulfillJSON(route, {
            items: [latest],
            page: { hasMore: false },
          });
        case "/v1/projects/project_shop/artifacts/sources/shop-source/metadata":
          return fulfillJSON(route, { ...sourceZip, current: false });
        default:
          return fulfillEmptyPageOrNotFound(route);
      }
    });
    await page.goto("/checks/new?project=project_shop&repeat=audit_original");
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 });
      await expect(
        page.getByRole("button", { name: "Start check", exact: true }),
      ).toBeEnabled();
      await page
        .getByRole("button", { name: "Use latest available revisions" })
        .click();
      await expect(
        page.getByText(/shop-source-r1 → shop-source-r2/),
      ).toBeVisible();
      await page
        .getByRole("button", { name: "Use original revisions", exact: true })
        .click();
      await expect(
        page.getByRole("button", { name: "Use latest · shop-source-r2" }),
      ).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
    }
    expect(writes).toEqual([]);
  });
}

for (const theme of ["dark", "light", "black"]) {
  test(`New check groups 67 types and searches closed sections in ${theme}`, async ({
    page,
  }) => {
    const profiles = [
      profileFixture("research-documents", {
        inputs: { documents: { required: false, media_types: ["text/plain"] } },
      }),
      profileFixture("project-discovery"),
      assertionProfileFixture(),
      ...["reference", "glossary", "examples", "changelog", "overview"].map(
        (suffix) =>
          profileFixture("catalog-" + suffix, {
            inputs: {
              openapi: { required: true, media_types: ["application/yaml"] },
            },
          }),
      ),
      ...Array.from({ length: 59 }, (_, i) =>
        profileFixture("project-notes-" + (i + 1)),
      ),
    ];
    const mutations: string[] = [];
    await mockAPI(page, async (route, request, url) => {
      if (request.method() !== "GET") mutations.push(url.pathname);
      if (url.pathname === "/v1/projects/project_shop/model-selection")
        return fulfillJSON(route, modelPreviewFixture());
      if (url.pathname === "/v1/projects/project_shop")
        return fulfillJSON(route, projectFixture(), 200, {
          ETag: `"${projectFixture().revision}"`,
        });
      if (url.pathname === "/v1/audit-profiles")
        return fulfillJSON(route, {
          items: profiles,
          page: { hasMore: false },
        });
      if (url.pathname === "/v1/projects/project_shop/artifacts") {
        const cursor = Number(url.searchParams.get("cursor") ?? 0);
        if (cursor === 4)
          return fulfillJSON(route, {
            items: [sourceZip],
            page: { hasMore: false },
          });
        return fulfillJSON(route, {
          items: Array.from({ length: 50 }, (_, i) =>
            materialFixture(`notes-${cursor * 50 + i}`, "text/plain"),
          ),
          page: { hasMore: true, nextCursor: String(cursor + 1) },
        });
      }
      const profile = profiles.find(
        (p) => url.pathname === `/v1/audit-profiles/${p.ref.name}/versions/1`,
      );
      if (profile)
        return fulfillJSON(route, profile, 200, {
          ETag: `"${profile.ref.digest}"`,
        });
      return fulfillEmptyPageOrNotFound(route);
    });
    const picker = page.locator(".start-type-picker");
    const rows = picker.locator(".ui-row-control");
    await page.addInitScript(
      (t) => localStorage.setItem("contractor.theme", t),
      theme,
    );
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.goto("/checks/new?project=project_shop&type=project-discovery");
    await expect(
      page.getByRole("region", { name: "Model preview" }),
    ).toBeVisible();
    await expect(picker.locator(".start-type-count")).toHaveText("67");
    await expect(rows.filter({ hasText: "Project overview" })).toHaveAttribute(
      "aria-current",
      "true",
    );
    await expect(
      picker.getByRole("button", { name: /^Source code/ }),
    ).toHaveAttribute("aria-expanded", "false");
    await expect(picker.getByText("Add materials")).toHaveCount(0);
    await expect(
      page.getByRole("button", { name: "Add materials", exact: true }),
    ).toHaveCount(1);
    const loadMore = page.getByRole("button", { name: "Load more materials" });
    await expect(picker.getByText("200 materials loaded")).toBeVisible();
    const topic = picker.getByRole("button", { name: /^API / });
    if ((await topic.getAttribute("aria-expanded")) === "false")
      await topic.click();
    await expect(rows).toHaveCount(8);
    for (const width of [1440, 1101, 1024, 821, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      if (width === 390) {
        await expect(loadMore).toBeVisible();
        await picker.locator("summary").click();
      }
      await expect(loadMore).toBeVisible();
      await expect(rows.first()).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      expect(
        await picker.evaluate((el) => el.scrollWidth - el.clientWidth),
      ).toBeLessThanOrEqual(1);
      if (
        process.env.CONTRACTOR_UI_POLISH_CAPTURE_DIR &&
        (width === 1440 || width === 390)
      ) {
        const folder = process.env.CONTRACTOR_UI_POLISH_CAPTURE_DIR;
        await mkdir(folder, { recursive: true });
        await (
          width === 1440 ? page.locator(".start-workbench") : picker
        ).screenshot({ path: join(folder, `picker-${theme}-${width}.png`) });
      }
    }
    const search = picker.getByRole("searchbox");
    await search.fill("notes 59");
    await expect(rows).toHaveCount(1);
    await rows.first().click();
    await expect(picker).toHaveJSProperty("open", false);
    await expect(
      page.getByRole("heading", { name: "Project notes 59", exact: true }),
    ).toBeVisible();
    await expect(page).toHaveURL(/type=project-notes-59/);
    await loadMore.click();
    await expect(loadMore).toHaveCount(0);
    await expect(
      page.getByText("shop-source-r1", { exact: true }).first(),
    ).toBeVisible();
    expect(mutations).toEqual([]);
  });
}
