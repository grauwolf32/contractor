import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import captures from "../../api/testdata/http-capture-cases.json" with { type: "json" };
import {
  HTTP_EXCHANGE_MEDIA_TYPE,
  type ArtifactMetadata,
} from "../src/api/artifacts";
import { artifactMetadata } from "../src/test/builders";
import { test, expect, type Route } from "@playwright/test";
import { createMaterialsReviewAPI } from "./support/materials-workspace";
import {
  fulfillJSON,
  fulfillResponse,
  fulfillContent,
  mockAPI,
} from "./support/mock-api";

async function fulfillReview(route: Route, response: Response) {
  const request = route.request();
  const url = new URL(request.url());
  if (
    request.method() === "GET" &&
    /\/artifacts\/[^/]+\/[^/]+$/.test(url.pathname) &&
    response.ok
  ) {
    const headers: Record<string, string> = {};
    response.headers.forEach((value, name) => {
      headers[name] = value;
    });
    await fulfillContent(
      route,
      await response.text(),
      response.headers.get("content-type")!,
      response.status,
      headers,
    );
  } else await fulfillResponse(route, response);
}

for (const theme of ["light", "dark", "black"])
  for (const width of [1440, 1024, 390]) {
    test(`Materials and confirmed chooser ${theme} ${width}px`, async ({
      page,
    }, info) => {
      await page.setViewportSize({ width, height: 1000 });
      await page.addInitScript(
        (theme) => localStorage.setItem("contractor.theme", theme),
        theme,
      );
      const api = createMaterialsReviewAPI();
      const reads: string[] = [],
        writes: string[] = [],
        errors: string[] = [];
      page.on("pageerror", (error) => errors.push(error.message));
      await mockAPI(page, async (route, request, url) => {
        (request.method() === "GET" ? reads : writes).push(
          url.pathname + url.search,
        );
        await fulfillReview(
          route,
          await api.fetch(
            new Request(url, {
              method: request.method(),
              headers: request.headers(),
              ...(request.method() === "GET"
                ? {}
                : { body: new Uint8Array(request.postDataBuffer() ?? []) }),
            }),
          ),
        );
      });
      const fromList = width === 390 && theme === "dark";
      if (fromList) {
        await page.goto("/projects?list=1");
        await page.getByPlaceholder("Filter projects").fill("Invoice");
        await page
          .getByRole("link", { name: /Invoice Lab/ })
          .first()
          .click();
        await page
          .locator("a.projects-tab")
          .filter({ hasText: "Materials" })
          .click();
      } else await page.goto("/projects/project_shop/artifacts");
      await expect(
        page.getByRole("heading", { name: "Materials", exact: true }),
      ).toBeVisible();
      await expect(
        page.getByRole("link", { name: "sources/invoice-worker", exact: true }),
      ).toBeVisible();
      if (theme === "dark")
        await page.screenshot({
          path: info.outputPath("library-" + width + ".png"),
          fullPage: true,
        });
      await page
        .getByRole("searchbox", { name: "Search materials" })
        .fill("invoice-worker");
      const row = page.getByRole("link", {
        name: "sources/invoice-worker",
        exact: true,
      });
      await expect(row).toHaveAttribute("href", /revision=worker-r3/);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      await page.screenshot({
        path: info.outputPath(`materials-${theme}-${width}.png`),
        fullPage: true,
      });
      await row.click();
      await expect(
        page.getByRole("heading", { level: 1, name: "sources/invoice-worker" }),
      ).toBeVisible();
      await expect(
        page.locator('nav[aria-label="Archive files"]'),
      ).toBeAttached();
      await expect(page.locator(".archive-file-content pre")).toContainText(
        "exportInvoices",
      );
      expect(
        reads.some((path) => path.endsWith("/archive?revision=worker-r3")),
      ).toBe(true);
      await expect(
        page.getByRole("button", { name: "Load preview", exact: true }),
      ).toHaveCount(0);
      const reader = await page
        .locator(".materials-detail-reader")
        .boundingBox();
      expect(reader!.width).toBeGreaterThan(
        width * (width <= 820 ? 0.78 : 0.5),
      );
      await page.screenshot({
        path: info.outputPath(`material-${theme}-${width}.png`),
        fullPage: true,
      });
      await page
        .getByRole("link", { name: "← Materials", exact: true })
        .click();
      await expect(
        page.getByRole("searchbox", { name: "Search materials" }),
      ).toHaveValue("invoice-worker");
      if (fromList) {
        await page
          .getByRole("link", { name: "Back to projects" })
          .first()
          .click();
        await expect(page.getByPlaceholder("Filter projects")).toHaveValue(
          "Invoice",
        );
        await expect(page).toHaveURL(/projects\?list=1/);
      }
      await page.goto(
        "/checks/new?project=project_shop&type=owasp-top10-2025-source-risk",
      );
      await page
        .getByRole("textbox", { name: "Your objective, in your own words" })
        .fill("Review exports for customer isolation");
      await page
        .getByLabel("Time limit", { exact: true })
        .selectOption("7 days");
      await page
        .getByRole("button", {
          name: "Choose source code material",
          exact: true,
        })
        .click();
      const picker = page.getByRole("dialog", {
        name: "Choose source code",
        exact: true,
      });
      await expect(picker).toBeVisible();
      await picker.getByRole("searchbox").fill("invoice-worker");
      await picker
        .getByRole("button", {
          name: "sources/invoice-worker@worker-r3",
          exact: true,
        })
        .click();
      await expect(
        picker.getByRole("button", { name: "Attach material", exact: true }),
      ).toBeEnabled();
      await page.screenshot({
        path: info.outputPath(`chooser-${theme}-${width}.png`),
      });
      await picker.getByRole("button", { name: "Cancel", exact: true }).click();
      await expect(
        page.getByRole("button", {
          name: "Choose source code material",
          exact: true,
        }),
      ).toBeVisible();
      await page
        .getByRole("button", {
          name: "Choose source code material",
          exact: true,
        })
        .click();
      await picker
        .getByRole("button", {
          name: "sources/invoice-worker@worker-r3",
          exact: true,
        })
        .click();
      await picker
        .getByRole("button", { name: "Attach material", exact: true })
        .click();
      await expect(
        page.getByRole("button", {
          name: "Change source code material",
          exact: true,
        }),
      ).toBeVisible();
      await expect(
        page.locator(".check-material-attachment").first(),
      ).toContainText("worker-r3");
      await expect(page.getByLabel("Time limit", { exact: true })).toHaveValue(
        "604800",
      );
      await expect(
        page.getByRole("textbox", {
          name: "Your objective, in your own words",
        }),
      ).toHaveValue("Review exports for customer isolation");
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      expect(writes).toEqual([]);
      expect(errors).toEqual([]);
      await page.screenshot({
        path: info.outputPath(`check-${theme}-${width}.png`),
        fullPage: true,
      });
    });
  }

test("inline upload attaches its saved revision and retains the composer", async ({
  page,
}) => {
  const api = createMaterialsReviewAPI();
  await mockAPI(page, async (route, request, url) =>
    fulfillReview(
      route,
      await api.fetch(
        new Request(url, {
          method: request.method(),
          headers: request.headers(),
          ...(request.method() === "GET"
            ? {}
            : { body: new Uint8Array(request.postDataBuffer() ?? []) }),
        }),
      ),
    ),
  );
  await page.goto(
    "/checks/new?project=project_shop&type=openapi-operation-trace",
  );
  await page
    .getByRole("textbox", { name: "Your objective, in your own words" })
    .fill("Keep this objective while adding a source");
  await page
    .getByRole("button", { name: "Choose source code material", exact: true })
    .click();
  const picker = page.getByRole("dialog", {
    name: "Choose source code",
    exact: true,
  });
  await picker
    .getByRole("button", { name: "Add material", exact: true })
    .click();
  const upload = page.getByRole("dialog", {
    name: "Add source code",
    exact: true,
  });
  await upload.getByLabel("Drop a file here").setInputFiles({
    name: "new-service.zip",
    mimeType: "application/zip",
    buffer: Buffer.from("synthetic ZIP fixture"),
  });
  await upload
    .getByRole("button", { name: "Add and attach", exact: true })
    .click();
  await expect(picker).not.toBeVisible();
  await expect(
    page
      .locator(".check-material-slot")
      .filter({ has: page.getByText("Source code", { exact: true }) }),
  ).toContainText("new-service");
  await expect(
    page.getByRole("textbox", { name: "Your objective, in your own words" }),
  ).toHaveValue("Keep this objective while adding a source");
});

test("returning from a material restores the phone list reading position", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 700 });
  const api = createMaterialsReviewAPI();
  await mockAPI(page, async (route, request, url) =>
    fulfillReview(
      route,
      await api.fetch(
        new Request(url, {
          method: request.method(),
          headers: request.headers(),
          ...(request.method() === "GET"
            ? {}
            : { body: new Uint8Array(request.postDataBuffer() ?? []) }),
        }),
      ),
    ),
  );
  await page.goto("/projects/project_shop/artifacts");
  const row = page.getByRole("link", {
    name: "outputs/discovered-routes.json",
    exact: true,
  });
  await row.scrollIntoViewIfNeeded();
  const readPosition = () =>
    page.locator(".materials-region").evaluate((el) => {
      const pane = el.closest<HTMLElement>(".ui-panes-detail");
      const owner =
        pane !== null &&
        pane.scrollHeight > pane.clientHeight &&
        /auto|scroll/.test(getComputedStyle(pane).overflowY)
          ? pane
          : document.scrollingElement;
      return owner?.scrollTop ?? 0;
    });
  const top = await readPosition();
  expect(top).toBeGreaterThan(100);
  await row.click();
  await expect(
    page.getByRole("heading", {
      level: 1,
      name: "outputs/discovered-routes.json",
    }),
  ).toBeVisible();
  await page.getByRole("link", { name: "← Materials", exact: true }).click();
  await expect(row).toBeAttached();
  await expect
    .poll(async () => Math.abs((await readPosition()) - top))
    .toBeLessThan(2);
  // A fold also replaces the location. Do not jump to the last file we read.
  const toggle = page.locator(".materials-collection-toggle").first();
  await toggle.evaluate((el) => el.scrollIntoView({ block: "center" }));
  const beforeFold = await readPosition();
  expect(beforeFold).toBeLessThan(top);
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await page.evaluate(
    () =>
      new Promise<void>((done) =>
        requestAnimationFrame(() => requestAnimationFrame(() => done())),
      ),
  );
  expect(Math.abs((await readPosition()) - beforeFold)).toBeLessThan(2);
});

for (const theme of ["dark", "light", "black"]) {
  test(`Project material groups keep exact links and return context in ${theme}`, async ({
    page,
  }) => {
    await page.addInitScript(
      (value) => localStorage.setItem("contractor.theme", value),
      theme,
    );
    const content = JSON.stringify({
      schema: "contractor.http.exchange.v1",
      capture: captures.cases[0]!.value,
      origin: { run_id: "run-test", invocation_id: "invocation-test" },
    });
    const api = createMaterialsReviewAPI(
      Array.from({ length: 12 }, (_, index) => ({
        content,
        metadata: artifactMetadata("records", `example-${index + 1}`, {
          mediaType: HTTP_EXCHANGE_MEDIA_TYPE,
          size: Buffer.byteLength(content),
        }),
      })),
    );
    const reads: string[] = [];
    const writes: string[] = [];
    await mockAPI(page, async (route, request, url) => {
      if (request.method() !== "GET") writes.push(url.pathname);
      else reads.push(url.pathname);
      const response = await api.fetch(
        new Request(url, {
          method: request.method(),
          headers: request.headers(),
        }),
      );
      if (url.pathname === "/v1/projects/project_shop/artifacts") {
        const { items, page } = await response.json();
        const subset = items.filter(
          (item: ArtifactMetadata) =>
            item.artifact.namespace === "records" ||
            item.artifact.namespace === "docs" ||
            item.artifact.name === "discovered-routes.json",
        );
        return fulfillJSON(route, { items: subset, page });
      }
      return fulfillReview(route, response);
    });
    const root = "/projects/project_shop/artifacts";
    const capture = async (
      target: ReturnType<typeof page.locator>,
      screen: string,
      width: number,
    ) => {
      const folder = process.env.CONTRACTOR_UI_POLISH_CAPTURE_DIR;
      if (folder && [390, 1440].includes(width)) {
        await mkdir(folder, { recursive: true });
        await target.screenshot({
          path: join(folder, `${screen}-${theme}-${width}.png`),
        });
      }
    };
    const fit = async (width: number) => {
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      for (const selector of [
        ".materials-library",
        ".materials-group-reader",
      ]) {
        const pane = page.locator(selector);
        if (await pane.count())
          expect(
            await pane.evaluate((el) => el.scrollWidth - el.clientWidth),
          ).toBeLessThanOrEqual(1);
      }
    };
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.goto(root);
    const http = page.getByRole("region", {
      name: "HTTP exchanges",
      exact: true,
    });
    const toggle = http.getByRole("button", { name: "HTTP exchanges" });
    await expect(toggle).toHaveAttribute("aria-expanded", "false");
    await expect(http.getByRole("list")).toHaveCount(0);
    for (const width of [1440, 1024, 760, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      await fit(width);
      await capture(page.locator(".materials-region"), "groups", width);
    }
    await toggle.click();
    await expect(http.getByRole("listitem")).toHaveCount(12);
    await toggle.click();
    expect(reads.filter((read) => read.includes("/records/"))).toEqual([]);
    await http
      .getByRole("link", { name: "View group: HTTP exchanges" })
      .click();
    const group = page.getByRole("navigation", { name: "Material group" });
    await expect(group.getByText("1 of 12")).toBeVisible();
    await expect(page.getByRole("tab", { name: "Request" })).toBeVisible();
    const next = group.getByRole("button", { name: "Next material" });
    await next.press("Enter");
    await expect(group.getByText("2 of 12")).toBeVisible();
    await expect(next).toBeFocused();
    await expect(page).toHaveURL(/records\/example-2\?revision=r1$/);
    await expect(page.getByRole("tab", { name: "Request" })).toBeVisible();
    expect(
      reads.filter(
        (read) =>
          read.includes("/records/") && !/\/example-[12](\/|$)/.test(read),
      ),
    ).toEqual([]);
    for (const width of [1440, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      await fit(width);
      await capture(page.locator(".project-artifact-page"), "exchanges", width);
    }
    await page.goBack();
    await expect(toggle).toHaveAttribute("aria-expanded", "false");
    const sort = page.getByLabel("Sort materials");
    await sort.selectOption("name");
    const docs = page.getByRole("region", { name: "Docs", exact: true });
    const open = docs.getByRole("link", { name: "View group: Docs" });
    await expect(open).toHaveAttribute(
      "href",
      /\/docs\/access-control.md\?revision=doc-r6$/,
    );
    await open.click();
    await expect(group.getByText("1 of 2")).toBeVisible();
    await expect(
      group.getByRole("button", { name: "Previous material" }),
    ).toBeDisabled();
    await expect(
      page.getByRole("heading", { level: 1, name: "docs/access-control.md" }),
    ).toBeVisible();
    await expect
      .poll(() =>
        reads.some((read) => read.endsWith("/docs/access-control.md")),
      )
      .toBe(true);
    expect(reads.filter((read) => read.includes("/test-accounts.md"))).toEqual(
      [],
    );
    await group.getByRole("button", { name: "Next material" }).click();
    await expect(page).toHaveURL(
      /docs\/test-accounts.md\?revision=accounts-r2$/,
    );
    await expect(group.getByText("2 of 2")).toBeVisible();
    await expect(
      page.getByRole("heading", {
        level: 1,
        name: "docs/test-accounts.md",
      }),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Download this revision" }),
    ).toBeVisible();
    for (const width of [320, 390, 760, 1024, 1440]) {
      await page.setViewportSize({ width, height: 1000 });
      await fit(width);
      await capture(page.locator(".project-artifact-page"), "reader", width);
    }
    await expect(group.getByRole("combobox")).toBeFocused();
    await group.getByRole("combobox").selectOption("0");
    await expect(page).toHaveURL(/docs\/access-control.md\?revision=doc-r6$/);
    await expect(group.getByRole("combobox")).toBeFocused();
    await group.getByRole("combobox").selectOption("1");
    await expect(page).toHaveURL(
      /docs\/test-accounts.md\?revision=accounts-r2$/,
    );
    await expect(
      group.getByRole("button", { name: "Next material" }),
    ).toBeDisabled();
    await page.getByRole("link", { name: "← Materials", exact: true }).click();
    await expect(sort).toHaveValue("name");
    await docs.getByRole("link", { name: "docs/test-accounts.md" }).click();
    await expect(group.getByText("2 of 2")).toBeVisible();
    const url = page.url();
    await page.goBack();
    await expect(sort).toHaveValue("name");
    await page.goto(url);
    await expect(
      page.getByRole("heading", { level: 1, name: "docs/test-accounts.md" }),
    ).toBeVisible();
    await expect(group).toHaveCount(0);
    expect(writes).toEqual([]);
  });
}
