import { log } from "node:console";
import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { chromium, expect } from "@playwright/test";
import { preview } from "./server.mjs";

const base = resolve("../.local/reports-ui");
await mkdir(base + "/screens", { recursive: true });
const server = preview(0);
await once(server, "listening");
const url = "http://127.0.0.1:" + server.address().port;
const browser = await chromium.launch();
const errors = [];
const context = await browser.newContext();
context.setDefaultTimeout(4800);
await context.addInitScript(() =>
  Object.defineProperty(globalThis.navigator, "clipboard", {
    value: {
      writeText: async (text) => {
        globalThis.__reportCopy = text;
      },
    },
  }),
);
context.on("page", (p) =>
  p.on("pageerror", (error) => errors.push(error.message)),
);
context.on("request", (r) => {
  if (
    r.method() !== "GET" ||
    (!r.url().startsWith(url + "/") &&
      !r.url().startsWith("file:") &&
      !r.url().startsWith("blob:")) ||
    r.url().includes("/v1/")
  )
    errors.push(r.method() + " " + r.url());
});
async function fit(f, label) {
  const bad = await f
    .locator(
      "body,.rp-right,.rp-left,.rp-body,.rp-tr,.rp-tiles button,.rp-modal[open],.rp-modal article,.rp-modal footer,.rp-head,.rp-ratings,.rp-project",
    )
    .evaluateAll((els) =>
      els
        .filter((e) => e.clientWidth && e.scrollWidth - e.clientWidth > 1)
        .map((e) => [e.className, e.scrollWidth, e.clientWidth]),
    );
  assert.deepEqual(bad, [], label);
}
const snap = (p, name) =>
  p.screenshot({ path: base + "/screens/" + name + ".png" });
try {
  for (const width of [1440, 1024, 821, 390, 320]) {
    const page = await context.newPage();
    await page.setViewportSize({ width, height: 960 });
    for (const theme of ["dark", "light", "black"]) {
      const name = width + "-" + theme;
      await page.goto(url + "/?version=new&theme=" + theme + "&width=" + width);
      const f = page.frameLocator("iframe");
      const tiles = f.locator(".rp-tiles button");
      await tiles.first().waitFor();
      await expect(tiles.locator("b")).toHaveText(["10", "12", "8", "3"]);
      assert.equal(await f.locator("html").getAttribute("data-theme"), theme);
      assert.equal(await f.locator(".rp-table button").count(), 6);
      await fit(f, name);
      await snap(page, name);
      await tiles.last().click();
      await f.locator(".rp-clear").waitFor();
      assert.equal(await f.locator(".rp-table button").count(), 3);
      await f.locator(".rp-clear").click();
      await f.locator(".rp-clear").waitFor({ state: "detached" });
      await f.getByLabel("Sort projects").selectOption("name");
      assert.match(
        await f.locator(".rp-table button").first().innerText(),
        /Billing/,
      );
      await f
        .locator(".rp-table button")
        .filter({ hasText: "Checkout" })
        .click();
      await expect(tiles.locator("b")).toHaveText(["2", "5", "3", "1"]);
      await fit(f, name + " project");
      if (theme === "dark") await snap(page, name + "-checkout");
      await f.getByLabel("Period").selectOption("7");
      await expect(tiles.locator("b")).toHaveText(["1", "4", "2", "1"]);
      await f.locator(".rp-table button").first().click();
      await f
        .getByRole("heading", { name: "Payment reconciliation" })
        .waitFor();
      await fit(f, name + " reader");
      await f.getByRole("button", { name: "Executive brief" }).click();
      const brief = f.getByRole("dialog");
      await brief.waitFor();
      assert.equal(await brief.locator("a").count(), 1);
      await brief.getByText("Copy brief").click();
      await brief.getByText("Copied", { exact: true }).waitFor();
      const copied = await f
        .locator("body")
        .evaluate(() => globalThis.__reportCopy);
      assert.match(copied, /4 awaiting review · 2 confirmed · 1 coverage gap/);
      assert.doesNotMatch(copied, /Billing/);
      await fit(f, name + " brief");
      if (theme === "dark") await snap(page, name + "-brief");
      if (width === 1440 && theme === "dark") {
        const source = await context.newPage();
        await source.goto(
          await brief.locator("a").first().getAttribute("href"),
        );
        await source
          .frameLocator("iframe")
          .locator(".rp-reader h1", { hasText: "Payment reconciliation" })
          .waitFor();
        await source.close();
        const download = page.waitForEvent("download");
        await brief.getByText("Download").click();
        assert.equal(
          (await download).suggestedFilename(),
          "executive-brief.md",
        );
      }
      await brief.getByLabel("Close brief").click();
      await f
        .getByRole("button", { name: "Overview", exact: true })
        .first()
        .click();
      await f
        .getByRole("button", { name: "All projects", exact: true })
        .click();
      await expect(tiles.locator("b")).toHaveText(["6", "10", "5", "3"]);
      if (width < 821)
        await f.getByText("Report list", { exact: true }).click();
      await f.getByLabel("Search reports").fill("refund");
      assert.equal(await f.locator(".rp-report").count(), 1);
      await f.locator(".rp-report").click();
      await f
        .getByRole("heading", { name: "Credit notes and refunds" })
        .waitFor();
    }
    await page.goto(
      url + "/?version=new&state=partial&theme=dark&width=" + width,
    );
    const f = page.frameLocator("iframe");
    await f.locator(".rp-warn").waitFor();
    assert.deepEqual(await f.locator(".rp-tiles button b").allTextContents(), [
      "10",
      "8+",
      "6+",
      "3+",
    ]);
    await fit(f, width + " partial");
    await snap(page, width + "-partial");
    await page.selectOption("#state", "empty");
    await f
      .getByRole("heading", { name: "No reports in this period" })
      .waitFor();
    assert(await f.getByText("Executive brief").isDisabled());
    await page.selectOption("#state", "normal");
    await f.locator(".rp-tiles").waitFor();
    await page.getByText("Working UI", { exact: true }).click();
    await expect(f.locator(".rp-tiles button b")).toHaveText([
      "10",
      "12",
      "8",
      "3",
    ]);
    await fit(f, width + " working UI");
    await snap(page, width + "-production");
    if (width <= 820)
      await f.getByRole("button", { name: "Report list" }).click();
    await f
      .getByRole("link", { name: "Payment reconciliation", exact: true })
      .click();
    await f.getByRole("button", { name: "Download summary" }).waitFor();
    await f.locator(".reports-markdown").waitFor();
    await fit(f, width + " working report");
    await snap(page, width + "-reader");
    await f
      .getByRole("button", { name: /Team brief/ })
      .first()
      .waitFor();
    await page.getByText("New design", { exact: true }).click();
    await f.locator(".rp-tiles").waitFor();
    await page.close();
    log(
      width,
      "all themes, working UI, filters, report, brief and limited data passed",
    );
  }
  for (const width of [1440, 390]) {
    const p = await context.newPage();
    await p.setViewportSize({ width, height: 960 });
    await p.goto(pathToFileURL(base + "/native/index.html").href);
    await p.locator(".rp-tiles").waitFor();
    await fit(p, width + " standalone");
    await p.locator(".rp-table button").first().click();
    await p.getByText("Executive brief").click();
    assert.equal(await p.locator("dialog a").count(), 2);
    await p.close();
  }
  assert.deepEqual(errors, []);
  log("Standalone Open Design document and request isolation passed");
} finally {
  await browser.close();
  server.close();
}
