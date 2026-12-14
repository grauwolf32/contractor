import { tmpdir } from "node:os";
import { join } from "node:path";

import { expect, test } from "@playwright/test";
import { operationsSnapshot } from "../src/test/builders-execution";
import {
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
} from "./support/mock-api";

const initial = "qwen4-orcarouter";
const proposed = "glm-5.3-flash";
const longName =
  "long-model-identifier-for-a-custom-worker-with-a-wide-context";

for (const theme of ["light", "dark", "black"]) {
  test(`model selection previews and saves at 390px and 1440px in ${theme}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript(
      (theme) => localStorage.setItem("contractor.theme", theme),
      theme,
    );
    const digest = `sha256:${"a".repeat(64)}`;
    let selection: { defaultModel: string; roles: Record<string, string> } = {
      defaultModel: initial,
      roles: {},
    };
    let revision = "1";
    await mockAPI(page, async (route, request, url) => {
      const path = url.pathname;
      if (path === "/v1/operations/settings/models") {
        if (request.method() === "PUT") {
          expect(request.headers()["if-match"]).toBe(`"1:${digest.slice(7)}"`);
          selection = request.postDataJSON();
          revision = "2";
        }
        return fulfillJSON(
          route,
          {
            configured: true,
            selection,
            revision,
            catalogDigest: digest,
            updatedAt: "2026-10-21T00:00:00Z",
            models: [initial, proposed, longName].map((id, index) => ({
              id,
              digest,
              upstreamModel: `fixture/${id}`,
              contextWindowTokens: 1000000,
              maxOutputTokens: id === proposed ? 128000 : 32768,
              policies: {
                planner: `planner_${index}@1`,
                worker: `worker_${index}@1`,
                summarizer: `summarizer_${index}@1`,
                audit_completion_worker: `audit_${index}@1`,
              },
            })),
          },
          200,
          {
            ETag: `"${revision}:${digest.slice(7)}"`,
            "Cache-Control": "no-store",
          },
        );
      }
      if (path === "/v1/operations/snapshot")
        return fulfillJSON(route, operationsSnapshot());
      if (path === "/v1/settings/git-key")
        return fulfillJSON(route, { configured: false });
      if (path === "/v1/operations/settings/scheduler")
        return fulfillJSON(
          route,
          {
            modelLimits: { "*": 1 },
            catalogDigest:
              "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            maxConcurrentToolRuns: 2,
            revision: "1",
            updatedAt: "2026-10-21T00:00:00Z",
          },
          200,
          {
            ETag: '"1:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"',
            "Cache-Control": "no-store",
          },
        );
      return fulfillEmptyPageOrNotFound(route);
    });
    await page.goto("/operations/settings#model-selection");
    const section = page.locator("#model-selection");
    await expect(
      section.getByRole("heading", { name: "Models", exact: true }),
    ).toBeVisible();
    const model = section.getByRole("combobox", {
      name: "Default model",
      exact: true,
    });
    const choices = section.getByLabel("Model changes to save");
    const save = section.getByRole("button", { name: "Save model defaults" });
    await expect(model).toBeVisible();
    await model.selectOption(proposed);
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 });
      const field = await model.boundingBox();
      const firstDisclosure = await section
        .locator("summary")
        .first()
        .boundingBox();
      expect(field!.y + field!.height).toBeLessThanOrEqual(firstDisclosure!.y);
      expect(field!.height).toBeGreaterThanOrEqual(44);
      await expect(model).toHaveCSS("appearance", "none");
      await expect(choices).toContainText(initial + " → " + proposed);
      const changes = await choices.boundingBox();
      const action = await save.boundingBox();
      const gap = action!.y - (changes!.y + changes!.height);
      expect(gap).toBeGreaterThanOrEqual(0);
      expect(gap).toBeLessThanOrEqual(20);
      expect(
        await section.evaluate((el) => el.scrollWidth <= el.clientWidth),
      ).toBe(true);
      await section.screenshot({
        path: join(tmpdir(), "model-draft-" + width + "-" + theme + ".png"),
      });
    }
    await section.getByText("Models by role", { exact: true }).click();
    const fields = section.getByRole("combobox");
    await expect(fields).toHaveCount(5);
    for (const field of await fields.all()) {
      await expect(field).toHaveCSS("appearance", "none");
      expect((await field.boundingBox())!.height).toBeGreaterThanOrEqual(44);
    }
    await expect(
      section.getByText(
        "Uses each Worker’s selected model and context window.",
      ),
    ).toBeVisible();
    await expect(
      section.getByRole("combobox", { name: "Summarizer model", exact: true }),
    ).toHaveValue("");
    await section.screenshot({
      path: join(tmpdir(), `contractor-model-inheritance-${theme}.png`),
    });
    const worker = section.getByRole("combobox", {
      name: "Worker model",
      exact: true,
    });
    await worker.selectOption(longName);
    await expect(choices).toContainText(longName);
    await expect(worker).toHaveAttribute("title", longName);
    expect(
      await worker.evaluate((el) =>
        parseFloat(getComputedStyle(el).paddingRight),
      ),
    ).toBeGreaterThanOrEqual(32);
    await expect(section.getByText("1 custom")).toBeVisible();
    expect(
      await section.evaluate((el) => el.scrollWidth <= el.clientWidth),
    ).toBe(true);
    await section
      .getByRole("button", { name: "Use default for all roles" })
      .click();
    await expect(worker).toHaveValue("");
    await expect(model).toHaveValue(proposed);
    await section
      .getByRole("combobox", { name: "Summarizer model", exact: true })
      .selectOption(initial);
    await expect(
      section.getByText("Unsaved changes", { exact: true }),
    ).toBeVisible();
    await expect(section.getByLabel("Model changes to save")).toContainText(
      initial + " → " + proposed,
    );
    await save.click();
    await expect(
      page.getByText("Model defaults saved for new executions."),
    ).toBeVisible();
    expect(selection).toEqual({
      defaultModel: proposed,
      roles: { summarizer: initial },
    });
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    const overflow = await section.evaluate(
      (element) => element.scrollWidth > element.clientWidth,
    );
    expect(overflow).toBe(false);
    await page
      .getByRole("combobox", { name: "Default model", exact: true })
      .focus();
    await section.screenshot({
      path: join(tmpdir(), `contractor-model-selection-${theme}.png`),
    });
  });
}
