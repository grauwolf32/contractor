import { test, expect } from "@playwright/test";
test.skip(process.env.CONTRACTOR_UI_STACK !== "1", "Requires the real Server");
test("shared places apply across Settings reloads", async ({ page }) => {
  await page.goto("/catalog/workflows");
  await page
    .getByLabel("Username")
    .fill(process.env.CONTRACTOR_UI_E2E_USERNAME!);
  await page
    .getByLabel("Password")
    .fill(process.env.CONTRACTOR_UI_E2E_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(
    page.getByRole("navigation", { name: "Primary navigation" }),
  ).toBeVisible();

  await page.goto("/operations/settings");
  const setting = page.getByRole("spinbutton", {
    name: /Concurrent steps · glm-5.3-flash/,
  });
  await expect(setting).toBeVisible();
  await setting.fill("4");
  await page.getByRole("button", { name: "Save scheduling limits" }).click();
  await expect(page.getByText("Model and tool limits saved.")).toBeVisible();
  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate(
      (t) => localStorage.setItem("contractor.theme", t),
      theme,
    );
    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      await page.reload();
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(setting).toHaveValue("4");
      const usage = page.getByRole("region", { name: "Observed usage" });
      await expect(usage).toContainText("glm-5.3-flash · 0 of 4");
      await expect(usage).toContainText("qwen4-orcarouter · 0 of 1");
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
    }
  }
});
