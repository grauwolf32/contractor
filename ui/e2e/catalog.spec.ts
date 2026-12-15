import { tmpdir } from "node:os";
import { join } from "node:path";
import operations from "../src/api/generated/server-operations.json" with { type: "json" };
import { expect, test } from "@playwright/test";

import {
  stageContract,
  workflowResource,
} from "../src/test/builders-execution";
import {
  authSession,
  fulfillJSON,
  fulfillEmptyPageOrNotFound,
  mockAPI,
  uiOrigin,
} from "./support/mock-api";

test("Catalog discovers exact Workflows and Agent usage from direct routes", async ({
  page,
}, testInfo) => {
  const origin = uiOrigin(testInfo);
  const digest = `sha256:${"1".repeat(64)}`;
  const secondDigest = `sha256:${"2".repeat(64)}`;
  const prompt =
    "# Evidence analyst\n\nRead the supplied evidence before drawing conclusions.\n\n- Cite the relevant files.\n- State uncertainty explicitly.";
  const agent = (version: "1" | "2") => {
    const exactDigest = version === "1" ? digest : secondDigest;
    return {
      ref: {
        kind: "agent-templates",
        name: "evidence-analyst",
        version,
        digest: exactDigest,
      },
      source: "operator",
      body: {
        description: "Investigates source evidence and explains findings.",
        runtime: "adk@1",
        instructions: {
          ref: "instructions/evidence-analyst.md",
          digest: exactDigest,
        },
        toolsets: [
          {
            ref: "run-artifacts@1",
            tools: ["read_artifact", "write_artifact"],
          },
        ],
        skills: [{ namespace: "skills", name: "research" }],
        sandboxProfile: "local-workdir@1",
      },
    };
  };
  const workflow = {
    ref: { name: "openapi-from-source", version: "1" },
    presentation: {
      displayName: "OpenAPI source analysis",
      description: "Build an API contract from one exact source artifact.",
    },
    entryStage: "analyze",
    parameters: { objective: { required: false } },
    inputs: {
      source: { required: true, mediaTypes: ["application/zip"] },
    },
    outputs: {
      openapi: { required: true, mediaTypes: ["application/yaml"] },
    },
  };

  await mockAPI(
    page,
    async (route, _request, url) => {
      const path = url.pathname;
      const version = path.includes("/versions/2") ? "2" : "1";
      const exactAgent = agent(version);
      let value: unknown = { items: [], page: { hasMore: false } };
      if (path.endsWith("/workflow-bindings"))
        value = {
          items: [
            {
              workflow: workflow.ref,
              stage: "analyze",
              logicalWorker: version === "1" ? "researcher" : "reviewer",
            },
          ],
          page: { hasMore: false },
        };
      else if (path.endsWith("/instructions"))
        value = {
          template: {
            templateId: exactAgent.ref.name,
            version,
            digest: exactAgent.ref.digest,
          },
          instructions: {
            ...exactAgent.body.instructions,
            text: version === "1" ? prompt : "# Evidence analyst v2",
          },
        };
      else if (
        path.startsWith("/v1/configurations/agent-templates/") &&
        path.includes("/versions/")
      )
        value = exactAgent;
      else if (path === "/v1/configurations/agent-templates") {
        const items = [agent("1"), agent("2")];
        const q = (url.searchParams.get("q") ?? "").toLowerCase();
        value = {
          items:
            q === ""
              ? items
              : items.filter((item) => item.ref.name.includes(q)),
          page: { hasMore: false },
        };
      } else if (path === "/v1/workflows") {
        const q = (url.searchParams.get("q") ?? "").toLowerCase();
        value = {
          items:
            q === "" ||
            `${workflow.ref.name} ${workflow.presentation.displayName} ${workflow.presentation.description}`
              .toLowerCase()
              .includes(q)
              ? [workflow]
              : [],
          page: { hasMore: false },
        };
      } else if (path === "/v1/workflows/openapi-from-source/versions/1")
        value = workflowResource(workflow.ref.name, workflow.ref.version, {
          ...workflow,
          stages: { analyze: stageContract() },
        });
      await fulfillJSON(route, value);
    },
    { session: authSession("owner", ["user"]) },
  );

  await page.goto("/catalog/workflows?keep=yes#section");
  await expect(page).toHaveURL(`${origin}/catalog/workflows?keep=yes#section`);
  await expect(
    page.getByRole("heading", { name: "OpenAPI source analysis" }),
  ).toBeVisible();
  await expect(
    page
      .getByRole("article")
      .getByText("Build an API contract from one exact source artifact."),
  ).toBeVisible();
  await expect(page.getByLabel("Version of openapi-from-source")).toHaveValue(
    "1",
  );
  await expect(
    page.getByText("openapi-from-source@1", { exact: true }),
  ).toBeVisible();
  await page.getByLabel("Search workflows").fill("API contract");
  await expect(page).toHaveURL(/q=API\+contract/);
  await expect(
    page.getByRole("heading", { name: "OpenAPI source analysis" }),
  ).toBeVisible();

  await page.getByRole("link", { name: "Agents", exact: true }).click();
  await page.getByLabel("Search agents").fill("evidence-analyst");
  await expect(page).toHaveURL(/q=evidence-analyst/);
  await page.getByLabel("Published version", { exact: true }).selectOption("1");
  await expect(
    page.getByRole("heading", {
      name: "Evidence analyst",
      level: 1,
      exact: true,
    }),
  ).toBeVisible();
  await expect(
    page
      .getByRole("region", { name: "Where used" })
      .getByText(/Worker researcher/),
  ).toBeVisible();
  await page.getByLabel("Published version", { exact: true }).selectOption("2");
  await expect(page).toHaveURL(
    /\/catalog\/agents\/evidence-analyst\/2\?q=evidence-analyst$/,
  );
  await expect(
    page.getByRole("heading", { name: "Evidence analyst v2", exact: true }),
  ).toBeVisible();
  await expect(
    page
      .getByRole("region", { name: "Where used" })
      .getByText(/Worker reviewer/),
  ).toBeVisible();
  await page
    .getByRole("region", { name: "Where used" })
    .getByRole("link", { name: /openapi-from-source@1/ })
    .click();
  await expect(
    page.getByRole("heading", { name: "OpenAPI source analysis" }),
  ).toBeVisible();
  await page.getByRole("link", { name: /evidence-analyst@2/ }).click();
  await expect(
    page.getByLabel("Published version", { exact: true }),
  ).toHaveValue("2");

  await page.getByRole("button", { name: "Source", exact: true }).click();
  await expect(page.locator(".catalog-prompt-source")).toHaveText(
    "# Evidence analyst v2",
  );
  await page.getByRole("button", { name: "Preview", exact: true }).click();
  await expect(
    page
      .getByRole("complementary", { name: "Agent capabilities" })
      .getByRole("link", { name: /skills\/research/ }),
  ).toBeVisible();
  await page.screenshot({
    path: testInfo.outputPath("catalog-agent-desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(
    page.getByRole("heading", { name: "Evidence analyst v2", exact: true }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: testInfo.outputPath("catalog-agent-mobile.png"),
    fullPage: true,
  });
  await page.locator(".library-design-technical summary").first().click();
  await expect(page.locator(".library-exact-contract").last()).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.goto("/catalog/skills?keep=yes#section");
  await expect(page).toHaveURL(`${origin}/catalog/skills?keep=yes#section`);
  await expect(
    page.getByRole("heading", { name: "Skills", exact: true }),
  ).toBeVisible();
});

test("all Library tabs keep the same navigation geometry", async ({ page }) => {
  await mockAPI(page, (route) => fulfillEmptyPageOrNotFound(route));
  await page.goto("/catalog/audit-presets");
  const nav = page.getByRole("navigation", { name: "Library sections" });
  const title = page.getByRole("heading", { name: "Library", exact: true });
  const studio = page.getByRole("link", { name: "Open Node Studio" });
  for (const width of [1440, 900, 820, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await title.waitFor();
    await page.evaluate(() => document.fonts.ready);
    const geometry = () =>
      Promise.all([title, nav, studio].map((item) => item.boundingBox()));
    const reference = await geometry();
    for (const name of [
      "Workflows",
      "Agents",
      "Operations",
      "Skills",
      "Files",
      "Check types",
    ]) {
      const tab = nav.getByRole("link", { name, exact: true });
      await tab.click();
      await expect(tab).toHaveAttribute("aria-current", "page");
      await expect.poll(geometry).toEqual(reference);
    }
  }
});

for (const theme of ["light", "dark", "black"]) {
  test(
    "Library operations preserve versions and filters in " + theme,
    async ({ page }) => {
      await page.addInitScript(
        (theme) => localStorage.setItem("contractor.theme", theme),
        theme,
      );
      await mockAPI(page, (route) => fulfillEmptyPageOrNotFound(route));
      await page.setViewportSize({ width: 1440, height: 940 });
      await page.goto("/catalog/operations");
      const nav = page.getByRole("navigation", { name: "Library sections" });
      await expect(
        nav.getByRole("link", { name: "Operations", exact: true }),
      ).toHaveAttribute("aria-current", "page");
      const search = page.getByRole("searchbox", { name: "Search operations" });
      const rows = page.getByLabel("Server operation versions");
      await expect(rows.getByRole("link")).toHaveCount(operations.length);
      await page.evaluate(() => document.fonts.ready);
      await page.screenshot({
        path: join(tmpdir(), `library-index-${theme}.png`),
      });
      await search.fill("document-");
      const links = rows.getByRole("link");
      await links.first().focus();
      await page.keyboard.press("ArrowDown");
      await expect(links.nth(1)).toBeFocused();
      await search.fill("document-compose");
      await expect(links).toHaveCount(1);
      await links.first().click();
      const composer = page.getByRole("article", {
        name: "document-compose@3",
      });
      await expect(composer).toContainText("2 alternatives");
      await expect(composer).toContainText("materials");
      await expect(search).toHaveValue("document-compose");
      await page.goto("/catalog/operations/document-apply/1?group=Documents");
      await page.evaluate(() => document.fonts.ready);
      for (const width of [1440, 1100, 900, 821, 760, 390]) {
        await page.setViewportSize({
          width,
          height: width === 390 ? 844 : 940,
        });
        const detail = page.getByRole("article", { name: "document-apply@1" });
        await expect(detail).toBeVisible();
        const grid = detail.locator(".operation-arguments");
        expect(
          await grid.evaluate((el) =>
            Array.from(el.children).every(
              (child) => child.scrollWidth <= child.clientWidth,
            ),
          ),
        ).toBe(true);
        await expect(
          detail.getByRole("button", { name: "Copy Server operation" }),
        ).toBeVisible();
        await expect(
          detail.getByText("Direct write", { exact: true }),
        ).toBeVisible();
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        expect(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        ).toBe(true);
        expect(
          await detail.evaluate((el) => el.scrollWidth <= el.clientWidth),
        ).toBe(true);
        if (width === 1440 || width === 390 || width === 821)
          await page.screenshot({
            path: join(tmpdir(), `library-operations-${theme}-${width}.png`),
            fullPage: width === 390,
          });
      }
      await page.getByRole("link", { name: "All operations" }).click();
      await expect(page.getByRole("combobox", { name: "Group" })).toHaveValue(
        "Documents",
      );
      await page.screenshot({
        path: join(tmpdir(), `library-list-${theme}-390.png`),
      });
      await page.getByRole("button", { name: "Direct writes" }).click();
      await expect(rows.getByRole("link")).toHaveCount(1);
      await rows.getByRole("link").click();
      await expect(
        page.getByRole("article", { name: "document-apply@1" }),
      ).toBeVisible();
      await page.getByRole("link", { name: "All operations" }).click();
      await expect(
        page.getByRole("button", { name: "Direct writes" }),
      ).toHaveAttribute("aria-pressed", "true");
      await page.goto("/catalog/operations/apply-action-result/1");
      await expect(
        page.getByRole("article", { name: "apply-action-result@1" }),
      ).toContainText("2 alternatives");
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
    },
  );
}
