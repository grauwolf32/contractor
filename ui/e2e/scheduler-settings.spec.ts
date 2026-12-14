import { tmpdir } from "node:os";
import { join } from "node:path";

import { expect, test } from "@playwright/test";
import { operationsSnapshot } from "../src/test/builders-execution";
import {
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
} from "./support/mock-api";

for (const theme of ["light", "dark", "black"]) {
  test(`model and tool limits fit and save at 390px in ${theme}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript(
      (theme) => localStorage.setItem("contractor.theme", theme),
      theme,
    );
    let settings = {
      catalogDigest:
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      modelLimits: { "fixture-a": 1, "fixture-b": 4 },
      maxConcurrentToolRuns: 2,
      revision: "1",
      updatedAt: "2026-10-23T00:00:00Z",
    };
    const writes: { ifMatch: string | undefined; body: unknown }[] = [];
    await mockAPI(page, async (route, request, url) => {
      const path = url.pathname;
      if (path === "/v1/operations/settings/scheduler") {
        if (request.method() === "PUT") {
          writes.push({
            ifMatch: request.headers()["if-match"],
            body: request.postDataJSON(),
          });
          settings = {
            ...settings,
            ...request.postDataJSON(),
            revision: "2",
            updatedAt: "2026-10-23T00:01:00Z",
          };
        }
        return fulfillJSON(route, settings, 200, {
          ETag: `"${settings.revision}:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"`,
          "Cache-Control": "no-store",
        });
      }
      if (path === "/v1/operations/snapshot")
        return fulfillJSON(route, operationsSnapshot());
      if (path === "/v1/operations/settings/models")
        return fulfillJSON(route, { configured: false, models: [] });
      if (path === "/v1/settings/git-key")
        return fulfillJSON(route, { configured: false });
      return fulfillEmptyPageOrNotFound(route);
    });
    await page.goto("/operations/settings#workflow-scheduling");

    const section = page.locator("#workflow-scheduling");
    const model = section.getByRole("spinbutton", {
      name: "Concurrent steps · fixture-a",
      exact: true,
    });
    const tool = section.getByRole("spinbutton", {
      name: "Concurrent Runs without a model",
      exact: true,
    });
    await expect(model).toHaveValue("1");
    await expect(tool).toHaveValue("2");
    await section
      .getByText("Saved scheduling settings", { exact: true })
      .click();
    await section.getByText("Technical details").click();
    await expect(
      section.getByText("maxConcurrentToolRuns", { exact: true }),
    ).toBeVisible();
    for (const field of [
      model,
      section.getByLabel("Concurrent steps · fixture-b", { exact: true }),
      tool,
    ]) {
      const box = await field.boundingBox();
      expect(box).not.toBeNull();
      expect(box!.x).toBeGreaterThanOrEqual(0);
      expect(box!.x + box!.width).toBeLessThanOrEqual(390);
    }
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
    await section.screenshot({
      path: join(tmpdir(), `contractor-scheduler-settings-${theme}.png`),
    });

    await tool.fill("6");
    await page.getByRole("button", { name: "Save scheduling limits" }).click();
    await expect(page.getByText("Model and tool limits saved.")).toBeVisible();
    expect(writes).toEqual([
      {
        ifMatch:
          '"1:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"',
        body: {
          modelLimits: { "fixture-a": 1, "fixture-b": 4 },
          maxConcurrentToolRuns: 6,
        },
      },
    ]);
    await expect(tool).toHaveValue("6");
  });
}
