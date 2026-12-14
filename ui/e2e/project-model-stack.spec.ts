import { test, expect } from "@playwright/test";
import { projectAPI, signInProject } from "./project-api";
test.skip(process.env.CONTRACTOR_UI_STACK !== "1", "Requires the real Server");

test("Project scope, conflicting changes, authored exceptions and inheritance", async ({
  page,
}) => {
  await signInProject(page);
  const call = projectAPI(page);
  const { projectId } = JSON.parse(
    await call("/v1/projects", {
      method: "POST",
      key: "project-model",
      body: { kind: "project", name: "Model settings" },
      status: 201,
    }),
  );
  const project = "/projects/" + projectId;
  const root = "/v1" + project;
  const settings = project + "/settings";
  await page.goto(settings);
  const select = page.getByLabel("Model for new runs and checks");
  const save = page.getByRole("button", { name: "Save model" });
  await expect(select).toHaveValue("");
  await select.selectOption("qwen4-orcarouter");
  await call(root, {
    method: "PATCH",
    match: "1",
    body: { description: "Concurrent edit" },
  });
  const conflict = page.waitForResponse(
    (r) => r.request().method() === "PATCH" && r.url().endsWith(root),
  );
  await save.click();
  expect((await conflict).status()).toBe(412);
  await expect(select).toHaveValue("qwen4-orcarouter");
  await page.getByRole("button", { name: "Discard and reload" }).click();
  await expect(select).toHaveValue("");
  await select.selectOption("qwen4-orcarouter");
  await save.click();
  await expect(
    page.locator("p").filter({ hasText: "Project model · qwen4-orcarouter" }),
  ).toBeVisible();
  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate(
      (t) => localStorage.setItem("contractor.theme", t),
      theme,
    );
    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(settings);
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(select).toHaveValue("qwen4-orcarouter");
      await expect(
        page.getByText(/qwen4-orcarouter · 1 concurrent step/),
      ).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      await page.goto(project + "/workflows/streamline-copy/1/run");
      const models = page.getByRole("region", { name: "Model preview" });
      await expect(models).toContainText("qwen4-orcarouter");
      await expect(models).toContainText("planner from project");
      await expect(models).toContainText("glm-5.3-flash");
      await expect(models).toContainText("worker from workflow");
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
    }
  }
  await page.goto(settings);
  await select.selectOption("");
  await save.click();
  await expect(
    page.locator("p").filter({ hasText: "Server default · glm-5.3-flash" }),
  ).toBeVisible();
  await page.reload();
  await expect(select).toHaveValue("");
});
