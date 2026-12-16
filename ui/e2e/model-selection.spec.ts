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
const longName = "m".repeat(75);
const names = [
  initial,
  proposed,
  "deepseek-v3.2",
  "gemini-2.5-flash",
  "claude-sonnet-4.5",
  "gpt-5-mini",
  "qwen3-coder",
  "mistral-small",
];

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
    const ids =
      theme === "black"
        ? [
            ...names,
            longName,
            ...Array.from({ length: 23 }, (_, n) => "profile-" + (n + 10)),
          ]
        : names;
    const original = Object.fromEntries(
      ids.map((id, n) => [id, [1, 4, 8, 8, 6, 4, 2, 4][n] ?? 2]),
    );
    let limits = { ...original };
    let scheduleRev = "1";
    const writes: string[] = [];
    await mockAPI(page, async (route, request, url) => {
      const path = url.pathname;
      if (path === "/v1/operations/settings/models") {
        if (request.method() === "PUT") {
          expect(request.headers()["if-match"]).toBe(`"1:${digest.slice(7)}"`);
          writes.push("models");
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
            models: ids.map((id, index) => ({
              id,
              digest,
              upstreamModel: `fixture/${id}`,
              contextWindowTokens:
                [
                  131072, 1000000, 163840, 1048576, 200000, 400000, 262144,
                  128000,
                ][index] ?? 128000,
              maxOutputTokens: id === proposed ? 128000 : 32768,
              policies:
                id === "mistral-small"
                  ? { worker: "worker_7@1" }
                  : {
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
        return fulfillJSON(
          route,
          operationsSnapshot("1", {
            schedulerCapacity: {
              revision: scheduleRev,
              catalogDigest: digest,
              observedAt: "2026-12-15T11:24:00Z",
              toolLanes: 2,
              profiles: Object.fromEntries(
                ids.map((id, n) => [
                  id,
                  {
                    occupied: [1, 4, 3, 5, 2, 0, 1, 0][n] ?? 1,
                    ...(n === 1
                      ? { blockedRunId: "run_" + "a".repeat(32) }
                      : {}),
                  },
                ]),
              ),
            },
          }),
        );
      if (path === "/v1/settings/git-key")
        return fulfillJSON(route, { configured: false });
      if (
        path === "/v1/operations/settings/scheduler" &&
        request.method() === "PUT"
      ) {
        expect(request.headers()["if-match"]).toBe(`"1:${digest.slice(7)}"`);
        writes.push("limits");
        expect(request.postDataJSON()).toEqual({
          modelLimits: { ...original, [proposed]: 2, "deepseek-v3.2": 2 },
          maxConcurrentToolRuns: 8,
        });
        limits = request.postDataJSON().modelLimits;
        scheduleRev = "2";
      }
      if (path === "/v1/operations/settings/scheduler")
        return fulfillJSON(
          route,
          {
            modelLimits: limits,
            catalogDigest: digest,
            maxConcurrentToolRuns: 8,
            revision: scheduleRev,
            updatedAt: "2026-10-21T00:00:00Z",
          },
          200,
          {
            ETag: `"${scheduleRev}:${digest.slice(7)}"`,
            "Cache-Control": "no-store",
          },
        );
      return fulfillEmptyPageOrNotFound(route);
    });
    await page.goto("/operations/settings#model-selection");
    const section = page.locator("#model-selection");
    const list = section.getByRole("region", { name: "Observed usage" });
    const model = section.getByRole("radio", {
      name: "Default model " + proposed,
    });
    const limit = (id: string) =>
      section.getByRole("spinbutton", {
        name: "Concurrent steps · " + id,
        exact: true,
      });
    await expect(model).toBeVisible();
    await expect(list.getByRole("radio")).toHaveCount(ids.length);
    await expect(
      section.getByRole("radio", { name: "Default model mistral-small" }),
    ).toBeDisabled();
    for (const width of [1440, 1120, 760, 390]) {
      await page.setViewportSize({ width, height: 900 });
      expect(
        await section.evaluate((el) => el.scrollWidth <= el.clientWidth),
      ).toBe(true);
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      if (theme === "black") {
        const label = await section
          .getByText(longName, { exact: true })
          .first()
          .boundingBox();
        const field = await limit(longName).boundingBox();
        expect(
          label!.x + label!.width <= field!.x ||
            label!.y + label!.height <= field!.y,
        ).toBe(true);
      }
      if (ids.length === 8 && theme === "dark" && width === 1440) {
        await section.scrollIntoViewIfNeeded();
        await page.screenshot({ path: join(tmpdir(), "settings-page.png") });
      }
      if (ids.length === 8)
        await section.screenshot({
          path: join(tmpdir(), `parallelism-${width}-${theme}.png`),
        });
    }
    await section.getByRole("button", { name: "At capacity 2" }).click();
    await expect(list.getByRole("radio")).toHaveCount(2);
    await model.check();
    await section.getByRole("button", { name: "Models by role" }).click();
    const dialog = page.getByRole("dialog");
    const fields = dialog.getByRole("combobox");
    await expect(fields).toHaveCount(5);
    for (const field of await fields.all()) {
      await expect(field).toHaveCSS("appearance", "none");
      expect((await field.boundingBox())!.height).toBeGreaterThanOrEqual(44);
      expect(
        await field.evaluate((el) =>
          parseFloat(getComputedStyle(el).paddingRight),
        ),
      ).toBeGreaterThanOrEqual(32);
    }
    if (theme === "black") {
      await dialog.getByLabel("Worker model").selectOption(longName);
      expect(
        await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth),
      ).toBe(true);
      await dialog.getByRole("button", { name: "Reset roles" }).click();
    }
    const assistant = dialog.getByLabel("Assistant model");
    await expect(assistant.locator("option:checked")).toHaveText(
      "Use Worker model · " + proposed,
    );
    await assistant.selectOption("mistral-small");
    await dialog.getByLabel("Summarizer model").selectOption(initial);
    await dialog.screenshot({
      path: join(tmpdir(), "roles-" + theme + ".png"),
    });
    await dialog.getByRole("button", { name: "Apply", exact: true }).click();
    await section
      .getByRole("button", { name: "All " + ids.length, exact: true })
      .click();
    await section.getByRole("button", { name: "Set multiple" }).click();
    await section.getByLabel("Select " + proposed, { exact: true }).check();
    const search = section.getByRole("searchbox");
    await search.fill("deepseek");
    await section.getByLabel("Select visible").check();
    await expect(section.getByText("2 selected · 1 hidden")).toBeVisible();
    const multi = section.getByLabel("Selected model limit");
    await multi.fill("33");
    const apply = section.getByRole("button", { name: "Apply to 2" });
    await expect(apply).toBeDisabled();
    await multi.fill("2");
    await apply.click();
    await expect(limit(proposed)).toHaveValue("2");
    await expect(limit(initial)).toHaveValue("1");
    await expect(list).toContainText(proposed + " · 4 of 4");
    await section.getByRole("button", { name: "Review changes" }).click();
    await expect(dialog.getByText(/4 in use/)).toBeVisible();
    await expect(dialog.getByLabel("Model changes to save")).toContainText(
      initial + " → " + proposed,
    );
    const roleLabel = dialog.getByText("Summarizer", { exact: true });
    expect(
      await roleLabel.evaluate(
        (el) =>
          el.clientHeight <=
          Math.ceil(parseFloat(getComputedStyle(el).lineHeight)),
      ),
    ).toBe(true);
    await dialog.screenshot({
      path: join(tmpdir(), "review-" + theme + ".png"),
    });
    await dialog
      .getByRole("button", { name: "Save scheduling limits" })
      .click();
    await expect(dialog.getByText("Scheduling limits saved.")).toBeVisible();
    await expect(
      dialog.getByRole("button", { name: "Save scheduling limits" }),
    ).toHaveCount(0);
    expect(writes).toEqual(["limits"]);
    await dialog.getByRole("button", { name: "Save model defaults" }).click();
    await expect(
      section.getByText("Model defaults saved for new executions."),
    ).toBeVisible();
    expect(writes).toEqual(["limits", "models"]);
    await expect(list).toContainText(proposed + " · 4 of 2 · Draining");
    await expect(model).toBeChecked();
    expect(selection).toEqual({
      defaultModel: proposed,
      roles: { summarizer: initial, assistant: "mistral-small" },
    });
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    await section
      .getByText("Saved scheduling settings", { exact: true })
      .click();
    await section.getByText("Technical details", { exact: true }).click();
    expect(
      await section.evaluate((el) => el.scrollWidth <= el.clientWidth),
    ).toBe(true);
  });
}
