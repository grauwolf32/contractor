import { once } from "node:events";
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { log } from "node:console";
import { chromium, expect } from "@playwright/test";
import { preview } from "./server.mjs";

const root = resolve("../.local/inbox-study");
await mkdir(root + "/screens", { recursive: true });
const server = preview(0);
await once(server, "listening");
const url = "http://127.0.0.1:" + server.address().port;
const browser = await chromium.launch();
const context = await browser.newContext();
context.setDefaultTimeout(5500);
const errors = [];
context.on("page", (p) => p.on("pageerror", (err) => errors.push(err.message)));
context.on("request", (r) => {
  if (
    r.method() !== "GET" ||
    r.url().includes("/v1/") ||
    (!r.url().startsWith(url + "/") &&
      !r.url().startsWith("file:") &&
      !r.url().startsWith("blob:") &&
      !r.url().startsWith("data:"))
  )
    errors.push(r.url());
});
await context.addInitScript(() =>
  Object.defineProperty(globalThis.navigator, "clipboard", {
    value: {
      writeText: async (text) => {
        globalThis.brief = text;
      },
    },
  }),
);
async function fit(f, label) {
  const overflow = await f
    .locator(
      "body,.ui-panes,.ui-panes-detail,.td-main,.td-projects,.td-focus,.td-controls,.td-metrics button,.td-tr,.td-section,.td-result,.td-row,.td-head,.td-task,.td-legend,.td-age",
    )
    .evaluateAll((els) =>
      els
        .filter((e) => e.clientWidth && e.scrollWidth - e.clientWidth > 1)
        .map((e) => [e.className, e.scrollWidth, e.clientWidth]),
    );
  assert.deepEqual(overflow, [], label);
}
const snap = (p, name) =>
  p.screenshot({ path: root + "/screens/" + name + ".png" });
try {
  const page = await context.newPage();
  const f = page.frameLocator("iframe");
  const metrics = f.locator(".td-metrics strong");
  const detail = f.locator(".ui-panes-detail");
  const items = f.locator(".td-result");
  const focus = f.locator(".td-primary");
  const visit = async (
    width = 1440,
    theme = "dark",
    state = "normal",
    version = "new",
  ) => {
    await page.setViewportSize({ width, height: 960 });
    await page.goto(
      url +
        "/?version=" +
        version +
        "&theme=" +
        theme +
        "&width=" +
        width +
        "&state=" +
        state,
    );
  };
  for (const width of [1440, 1024, 821, 820, 760, 390, 320]) {
    for (const theme of ["dark", "light", "black"]) {
      await visit(width, theme);
      await expect(metrics).toHaveText(["12", "2", "3", "2"]);
      await expect(f.locator(".td-age b")).toHaveText(["3", "5", "4"]);
      await expect(f.locator(".td-focus h2")).toContainText("charged twice");
      await fit(f, width + "-" + theme);
      await snap(page, width + "-" + theme);
    }
    await f.locator(".td-age button").last().click();
    await expect(items).toHaveCount(4);
    await expect(detail.locator("h1")).toHaveText("Needs review · 4");
    await fit(f, width + "-older");
    await items.first().click();
    await expect(detail).toContainText("Two payment records share");
    await expect(detail).not.toContainText("could not be loaded");
    await expect(detail).toContainText("1 of 4");
    await detail.getByRole("button", { name: "Next item" }).click();
    await expect(detail).toContainText("2 of 4");
    await detail.locator(".td-reader-back").click();
    await expect(items).toHaveCount(4);
    await detail.locator(".td-back").click();
    await expect(metrics).toHaveText(["12", "2", "3", "2"]);
    if (width <= 820) {
      await f.getByRole("button", { name: "Queue", exact: true }).click();
      await expect(f.locator(".td-side")).toBeVisible();
      await f.locator(".td-link").click();
      await expect(focus).toBeVisible();
    }
  }
  await visit();
  for (const [index, total] of [3, 5, 4].entries()) {
    await f.locator(".td-age button").nth(index).click();
    await expect(items).toHaveCount(total);
    await expect(detail.locator("h1")).toHaveText("Needs review · " + total);
    await detail.locator(".td-back").click();
  }
  await expect(metrics).toHaveText(["12", "2", "3", "2"]);
  await f.locator(".td-side select").selectOption("oldest");
  await expect(detail.locator(".td-focus h2")).toContainText(
    "Cancelled orders",
  );
  await f.locator(".td-projects button.td-tr").first().click();
  await expect(items).toHaveCount(4);
  await expect(detail).toContainText("Checkout");
  await detail.locator(".td-back").click();
  await expect(metrics).toHaveText(["4", "0", "1", "1"]);
  await detail.getByRole("button", { name: "Copy brief" }).click();
  const brief = await f.locator("body").evaluate(() => globalThis.brief);
  assert.match(brief, /Checkout/);
  assert.doesNotMatch(brief, /Billing/);
  await detail
    .getByRole("combobox", { name: "Project" })
    .selectOption("billing");
  await expect(metrics).toHaveText(["3", "1", "1", "0"]);
  await f.locator(".td-search input").fill("ledger");
  await expect(f.locator(".td-row")).toHaveCount(1);
  await f.locator(".td-row").click();
  await expect(detail).toContainText("Two ledger entries");
  await visit();
  await focus.click();
  await expect(detail).toContainText("Possible issue 1 of 12");
  await detail.getByRole("button", { name: /Not an issue/ }).click();
  await detail.getByText("Use issue summary", { exact: true }).click();
  await detail.getByRole("button", { name: /Record decision/ }).click();
  await expect(detail).toContainText("Possible issue 1 of 11");
  await expect(detail).toContainText("Two ledger entries");
  await f.locator(".td-reader-back").click();
  await expect(metrics).toHaveText(["11", "2", "3", "2"]);
  await expect(f.locator(".td-age b")).toHaveText(["3", "5", "3"]);
  await visit(390, "light", "clear");
  await expect(metrics).toHaveText(["0", "2", "3", "2"]);
  await focus.click();
  await expect(detail).toContainText("Time limit reached");
  await visit(1440, "dark", "partial");
  await expect(metrics).toHaveText(["12", "2", "2+", "2"]);
  await expect(f.locator(".td-notice")).toBeVisible();
  await snap(page, "partial");
  await f.locator(".td-metrics button").nth(2).click();
  await expect(items).toHaveCount(2);
  await items.first().click();
  await expect(detail).toContainText("The review covered cart totals");
  await visit(390, "dark", "empty");
  await expect(f.locator(".td-empty")).toContainText("Your inbox is clear");
  await expect(metrics).toHaveCount(0);
  for (const width of [1440, 1024, 821, 820, 760, 390, 320]) {
    for (const theme of ["dark", "light", "black"]) {
      await visit(width, theme, "normal", "production");
      await expect(metrics).toHaveText(["12", "2", "3", "2"]);
      await expect(f.locator(".td-age b")).toHaveText(["3", "5", "4"]);
      await expect(detail.locator(".td-focus h2")).toContainText(
        "charged twice",
      );
      await fit(f, "working-" + width + "-" + theme);
      await snap(page, "working-" + width + "-" + theme);
    }
    await f.locator(".td-age button").last().click();
    await expect(items).toHaveCount(4);
    await fit(f, "working-older-" + width);
    await items.first().click();
    await expect(detail).toContainText("1 of 4");
    if (width <= 820) {
      await detail.getByRole("link", { name: "Inbox", exact: true }).click();
    } else {
      await detail.locator(".td-reader-back").click();
    }
    await expect(items).toHaveCount(4);
    await detail.locator(".td-back").click();
    await expect(metrics).toHaveText(["12", "2", "3", "2"]);
    if (width <= 820) {
      await f.getByRole("button", { name: "Queue", exact: true }).click();
      await expect(f.locator(".td-side")).toBeVisible();
      await f.locator(".td-link").click();
      await expect(focus).toBeVisible();
    }
  }
  await visit(1440, "dark", "normal", "production");
  await expect(metrics).toHaveText(["12", "2", "3", "2"]);
  await f.locator(".td-side select").selectOption("oldest");
  await expect(detail.locator(".td-focus h2")).toContainText(
    "Cancelled orders",
  );
  await detail
    .getByRole("combobox", { name: "Project" })
    .selectOption("project_billing");
  await expect(metrics).toHaveText(["3", "1", "1", "0"]);
  await detail.getByRole("button", { name: "Copy brief" }).click();
  const scoped = await f.locator("body").evaluate(() => globalThis.brief);
  assert.match(scoped, /Billing/);
  assert.doesNotMatch(scoped, /Checkout/);
  await f.locator(".td-search input").fill("ledger");
  await expect(f.locator(".inbox-sections .ui-row-control")).toHaveCount(1);
  await focus.click();
  await expect(detail).toContainText("1 of 1");
  await expect(detail).toContainText("Two ledger entries");
  await visit(1440, "light", "partial", "production");
  await expect(metrics).toHaveText(["12", "2", "2+", "2"]);
  await detail.getByRole("button", { name: "Copy brief" }).click();
  assert.match(
    await f.locator("body").evaluate(() => globalThis.brief),
    /Incomplete counts for Reports ready/,
  );
  await visit(390, "black", "empty", "production");
  await expect(f.locator(".td-empty")).toContainText("Your Inbox is clear");
  await visit(1440, "dark", "normal", "production");
  await focus.click();
  await expect(detail).toContainText("1 of 12");
  await detail.getByRole("button", { name: /Not an issue/ }).click();
  await detail.getByText("Use issue summary", { exact: true }).click();
  await detail.getByRole("button", { name: /Record decision/ }).click();
  await expect(detail).toContainText("1 of 11");
  await expect(detail).toContainText("Two ledger entries");
  await f.locator(".td-reader-back").click();
  await expect(metrics).toHaveText(["11", "2", "3", "2"]);
  await page.getByRole("button", { name: "New design" }).click();
  await expect(metrics).toHaveText(["12", "2", "3", "2"]);
  await page.goto(pathToFileURL(root + "/native/index.html").href);
  await expect(page.locator(".td-metrics strong")).toHaveText([
    "12",
    "2",
    "3",
    "2",
  ]);
  await fit(page, "standalone");
  await snap(page, "standalone");
  await page.locator(".td-primary").click();
  await expect(page.locator(".td-main")).toContainText(
    "Two payment records share",
  );
  assert.deepEqual(errors, []);
  log(
    "Inbox comparison passed · 42 layout/theme combinations, filtered counts, item navigation, sample decision, brief, empty and partial data, working UI and standalone. No API traffic.",
  );
} finally {
  await browser.close();
  server.close();
}
