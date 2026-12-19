import { expect, test, type Page } from "@playwright/test";
import type { components } from "../src/api/generated/public";
import { projectAPI, signInProject } from "./project-api";

test.use({ trace: "off" }); // A write-only Gateway key must never enter a trace.
test.skip(
  process.env.CONTRACTOR_UI_STACK !== "1",
  "Requires the real MCP stack",
);

type Resource = components["schemas"]["RuntimeConfigResource"];
type Binding = components["schemas"]["RuntimeLabelBinding"];
type Run = components["schemas"]["RunStatus"];

async function control(page: Page, action: string) {
  const response = await page.request.post(
    process.env.CONTRACTOR_UI_E2E_CONTROL_URL + "/" + action,
    {
      headers: {
        Authorization: "Bearer " + process.env.CONTRACTOR_UI_E2E_CONTROL_TOKEN,
      },
    },
  );
  expect(response.ok()).toBe(true);
  return response;
}

test("Restricted multi-service connection survives publication loss, replay, restart and reviewed Repeat", async ({
  page,
}, info) => {
  test.setTimeout(360_000);
  await signInProject(page);
  const call = projectAPI(page);
  const initial: Binding = JSON.parse(
    await call("/v1/operations/runtime-labels/default"),
  );
  for (let i = 0; i < 199; i++) {
    await call(
      "/v1/operations/runtime-labels/a-" + String(i).padStart(3, "0"),
      {
        method: "PUT",
        match: "*",
        key: "mcp-empty-" + i,
        body: { config: initial.config },
        status: 201,
      },
    );
  }
  let pages = 0;
  page.on("response", (response) => {
    if (
      new URL(response.url()).pathname === "/v1/operations/runtime-labels" &&
      response.request().method() === "GET"
    )
      pages++;
  });
  await page.goto("/catalog/workflows/mcp-product/1");
  await page
    .getByRole("button", { name: "Configure Run", exact: true })
    .click();
  await page
    .locator('[name="parameter-question"]')
    .fill("Retain my documentation question");
  await expect(
    page.getByRole("button", { name: "Start Workflow Run", exact: true }),
  ).toBeDisabled();
  await page
    .getByRole("link", { name: "Set up a connection in Operations" })
    .click();
  const privateMaterial = (await (await control(page, "mcp-key")).json()) as {
    endpoint: string;
    key: string;
  };

  // Drop only replies from real committed mutations. The browser must retain
  // each original key and the Server must return its original receipt.
  const mutations = new Map<string, string[]>();
  const lost = new Set<string>();
  for (const [path, method] of [
    ["/v1/operations/runtime-credentials", "POST"],
    ["/v1/operations/runtime-configs", "POST"],
    ["/v1/operations/runtime-labels/zz-docs", "PUT"],
  ] as const) {
    await page.route("**" + path, async (route) => {
      if (route.request().method() !== method) return route.continue();
      const keys = mutations.get(path) ?? [];
      keys.push(route.request().headers()["idempotency-key"]!);
      mutations.set(path, keys);
      const response = await route.fetch({
        url: route
          .request()
          .url()
          .replace(
            process.env.CONTRACTOR_UI_E2E_API_URL!,
            process.env.CONTRACTOR_UI_E2E_API_DIRECT_URL!,
          ),
      });
      expect(response.status()).toBe(201);
      if (!lost.has(path)) {
        lost.add(path);
        await route.abort("failed");
      } else await route.fulfill({ response });
    });
  }
  let dialog = page.getByRole("dialog", { name: "Create Runtime credential" });
  await expect(dialog.getByLabel("Runtime credential ID")).toBeFocused();
  await dialog.getByLabel("Runtime credential ID").fill("mcp-product-key");
  await dialog
    .getByLabel("Approved MCP endpoint")
    .fill(privateMaterial.endpoint);
  await dialog
    .getByLabel("Restricted MCP key · write only")
    .fill(privateMaterial.key);
  await dialog
    .getByRole("button", { name: "Create active Runtime credential" })
    .click();
  await expect(dialog.getByRole("alert")).toBeVisible();
  await dialog
    .getByRole("button", { name: "Close Runtime credential form" })
    .click();
  await page.getByRole("button", { name: "Set up MCP connection" }).click();
  await expect(
    dialog.getByLabel("Restricted MCP key · write only"),
  ).toHaveValue("");
  await dialog
    .getByRole("button", { name: "Use existing key reference" })
    .click();
  dialog = page.getByRole("dialog", { name: "Publish RuntimeConfig" });
  await dialog.getByLabel("RuntimeConfig name").fill("mcp-product");
  await dialog
    .getByRole("button", { name: "Publish RuntimeConfig", exact: true })
    .click();
  await expect(dialog.getByRole("alert")).toBeVisible();
  await dialog
    .getByRole("button", { name: "Close RuntimeConfig form" })
    .click();
  await page
    .getByRole("button", { name: "Resume MCP connection setup" })
    .click();
  await expect(dialog.getByLabel("RuntimeConfig name")).toHaveValue(
    "mcp-product",
  );
  await dialog
    .getByRole("button", { name: "Publish RuntimeConfig", exact: true })
    .click();
  dialog = page.getByRole("dialog", { name: "Runtime label bindings" });
  await dialog.getByLabel("New label").fill("zz-docs");
  await dialog.getByRole("button", { name: "Create binding" }).click();
  await expect(dialog.getByRole("alert")).toBeVisible();
  await dialog.getByRole("button", { name: "Close Runtime bindings" }).click();
  await page
    .getByRole("button", { name: "Resume MCP connection setup" })
    .click();
  await dialog.getByRole("button", { name: "Create binding" }).click();
  await page.getByRole("link", { name: "Return to Run draft" }).click();
  const configure = page.getByRole("button", {
    name: "Configure Run",
    exact: true,
  });
  if (await configure.isVisible()) await configure.click();
  await expect(page.locator('[name="parameter-question"]')).toHaveValue(
    "Retain my documentation question",
  );
  await expect(
    page.getByRole("option", { name: "zz-docs", exact: true }),
  ).toBeAttached();
  await page.getByLabel("Tool connection").selectOption("zz-docs");
  expect(pages).toBeGreaterThanOrEqual(5);
  expect(mutations.get("/v1/operations/runtime-credentials")).toHaveLength(1);
  for (const keys of [...mutations.values()].slice(1)) {
    expect(keys).toHaveLength(2);
    expect(keys[0]).toBe(keys[1]);
  }
  for (const path of mutations.keys()) await page.unroute("**" + path);
  const safeBrowserState = await page.evaluate(() =>
    JSON.stringify([localStorage, sessionStorage, history.state]),
  );
  expect(safeBrowserState.includes(privateMaterial.key)).toBe(false);
  expect((await page.content()).includes(privateMaterial.key)).toBe(false);

  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate((value) => {
      localStorage.setItem("contractor.theme", value);
      document.documentElement.dataset.theme = value;
    }, theme);
    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 1000 });
      await expect(page.getByLabel("Tool connection")).toHaveValue("zz-docs");
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      await page.screenshot({
        path: info.outputPath(`mcp-${theme}-${width}.png`),
      });
    }
  }
  let original = "";
  const createKeys: string[] = [];
  await page.route("**/v1/runs", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    createKeys.push(route.request().headers()["idempotency-key"]!);
    const response = await route.fetch({
      url: route
        .request()
        .url()
        .replace(
          process.env.CONTRACTOR_UI_E2E_API_URL!,
          process.env.CONTRACTOR_UI_E2E_API_DIRECT_URL!,
        ),
    });
    expect(
      response.status(),
      response.status() === 202
        ? "Run accepted"
        : (await response.text()).slice(0, 2048),
    ).toBe(202);
    const result = (await response.json()) as { runId: string };
    if (original === "") {
      original = result.runId;
      await route.abort("failed");
    } else {
      expect(result.runId).toBe(original);
      await route.fulfill({ response });
    }
  });
  await page
    .getByRole("button", { name: "Start Workflow Run", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Retry same request" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Retry same request" }).click();
  await expect(page).toHaveURL(new RegExp("/runs/" + original + "$"));
  expect(createKeys).toHaveLength(2);
  expect(createKeys[0]).toBe(createKeys[1]);
  await page.unroute("**/v1/runs");
  const status = async (id: string): Promise<Run> =>
    JSON.parse(await call("/v1/runs/" + id));
  await expect
    .poll(async () => (await status(original)).state, { timeout: 90_000 })
    .toBe("succeeded");
  const first = await status(original);
  const oldBinding = first.runtimeConfiguration.labels.find(
    (value) => value.label === "zz-docs",
  )!;
  expect(oldBinding.config.version).toBe("1");
  const v1: Resource = JSON.parse(
    await call("/v1/operations/runtime-configs/mcp-product/versions/1"),
  );
  const v2: Resource = JSON.parse(
    await call("/v1/operations/runtime-configs", {
      method: "POST",
      key: "mcp-product-v2",
      status: 201,
      body: { ...v1.document, metadata: { name: "mcp-product", version: "2" } },
    }),
  );
  const v3: Resource = JSON.parse(
    await call("/v1/operations/runtime-configs", {
      method: "POST",
      key: "mcp-product-v3",
      status: 201,
      body: { ...v1.document, metadata: { name: "mcp-product", version: "3" } },
    }),
  );
  await page.goto("/operations/configuration");
  const manage = page.getByRole("button", {
    name: "Manage bindings for mcp-product@1",
  });
  await page
    .locator("summary.ops-resource-heading")
    .filter({ hasText: "mcp-product@1" })
    .click();
  await manage.click();
  const card = page
    .locator("article.runtime-binding-card")
    .filter({ hasText: "zz-docs" });
  await card
    .getByLabel("RuntimeConfig for zz-docs")
    .selectOption(`${v2.ref.name}@${v2.ref.version}:${v2.ref.digest}`);
  let concurrentWrite = false;
  await page.route("**/v1/operations/runtime-labels/zz-docs", async (route) => {
    if (route.request().method() === "PUT" && !concurrentWrite) {
      concurrentWrite = true;
      expect(route.request().headers()["if-match"]).toBe(
        JSON.stringify(oldBinding.bindingRevision),
      );
      // Commit the concurrent write after the UI has formed its request.
      // Live refresh is allowed; it cannot change these already sent headers.
      await call("/v1/operations/runtime-labels/zz-docs", {
        method: "PUT",
        key: "mcp-concurrent-rebind",
        match: oldBinding.bindingRevision,
        body: { config: v3.ref },
        status: 200,
      });
    }
    await route.continue();
  });
  const stale = page.waitForResponse(
    (response) =>
      response.request().method() === "PUT" &&
      response.url().endsWith("/runtime-labels/zz-docs") &&
      response.request().headers()["idempotency-key"] !==
        "mcp-concurrent-rebind",
  );
  await card
    .getByRole("button", { name: "Rebind with current revision" })
    .click();
  expect((await stale).status()).toBe(412);
  await expect(
    card.getByText("Binding changed in another view."),
  ).toBeVisible();
  await expect(
    card.getByRole("button", { name: "Rebind with current revision" }),
  ).toBeDisabled();
  await card.getByRole("button", { name: "Reload binding" }).click();
  await expect(
    card.getByRole("button", { name: "Rebind with current revision" }),
  ).toBeEnabled();
  const reviewed = page.waitForResponse(
    (response) =>
      response.request().method() === "PUT" &&
      response.url().endsWith("/runtime-labels/zz-docs"),
  );
  await card
    .getByRole("button", { name: "Rebind with current revision" })
    .click();
  expect((await reviewed).status()).toBe(200);
  await page.goto("/runs/" + original);
  await control(page, "restart-server");
  // Authentication is incarnation-scoped; the same owner signs in again.
  await signInProject(page);
  expect((await status(original)).runtimeConfiguration).toEqual(
    first.runtimeConfiguration,
  );
  await page.goto("/runs/" + original);
  await page
    .getByRole("button", { name: "Configure another Run", exact: true })
    .click();
  await expect(
    page
      .getByText(
        /Runtime label.*now resolves to a different immutable configuration/i,
      )
      .first(),
  ).toBeVisible();
  const start = page.getByRole("button", {
    name: "Start Workflow Run",
    exact: true,
  });
  await expect(start).toBeDisabled();
  await page
    .getByRole("checkbox", { name: /I reviewed the retained inputs/ })
    .check();
  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate((value) => {
      localStorage.setItem("contractor.theme", value);
      document.documentElement.dataset.theme = value;
    }, theme);
    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 1000 });
      await expect(start).toBeEnabled();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      await page.screenshot({
        path: info.outputPath(`mcp-repeat-${theme}-${width}.png`),
      });
    }
  }

  const repeatReply = page.waitForResponse(
    (response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname === "/v1/runs",
  );
  await start.click();
  const repeated = (await (await repeatReply).json()) as { runId: string };
  expect(repeated.runId).not.toBe(original);
  await expect
    .poll(async () => (await status(repeated.runId)).state, { timeout: 90_000 })
    .toBe("succeeded");
  expect(
    (await status(repeated.runId)).runtimeConfiguration.labels.find(
      (value) => value.label === "zz-docs",
    )!.config.version,
  ).toBe("2");
  for (const id of [original, repeated.runId]) {
    const cost = JSON.parse(await call("/v1/runs/" + id + "/llm-cost"));
    expect(cost.calls).toBe("6");
  }
  await control(page, "mcp-denied");
  await page.goto("/catalog/workflows/mcp-product/1");
  await page
    .getByRole("button", { name: "Configure Run", exact: true })
    .click();
  await page
    .locator('[name="parameter-question"]')
    .fill("Denied model key must not call MCP");
  await page.getByLabel("Tool connection").selectOption("zz-denied");
  const failedReply = page.waitForResponse(
    (response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname === "/v1/runs",
  );
  await page
    .getByRole("button", { name: "Start Workflow Run", exact: true })
    .click();
  const failed = (await (await failedReply).json()) as { runId: string };
  await expect
    .poll(async () => (await status(failed.runId)).state, { timeout: 90_000 })
    .toBe("failed");
  const failureStatus = await status(failed.runId);
  expect(failureStatus.attempts[0]?.termination?.code).toBe(
    "allocation_preparation_failed",
  );
  expect(failureStatus.attempts[0]?.termination?.retryable).toBe(false);
  await page.goto("/runs/" + failed.runId);
  await expect(page.getByLabel("Run failed in docs")).toContainText(
    "Worker allocation preparation failed",
  );
  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate((value) => {
      localStorage.setItem("contractor.theme", value);
      document.documentElement.dataset.theme = value;
    }, theme);
    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 1000 });
      await expect(page.getByLabel("Run failed in docs")).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      await page.screenshot({
        path: info.outputPath(`mcp-failed-${theme}-${width}.png`),
      });
    }
  }

  expect((await page.content()).includes(privateMaterial.key)).toBe(false);
});
