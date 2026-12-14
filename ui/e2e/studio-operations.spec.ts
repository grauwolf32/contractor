import { test, expect } from "@playwright/test";
import operations from "../src/api/generated/server-operations.json" with { type: "json" };
import { mockAPI, fulfillEmptyPageOrNotFound } from "./support/mock-api";

for (const width of [390, 1440])
  for (const theme of ["light", "dark", "black"]) {
    test(`Studio operation picker at ${width}px in ${theme}`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.addInitScript(
        (t) => localStorage.setItem("contractor.theme", t),
        theme,
      );
      await mockAPI(page, (route) => fulfillEmptyPageOrNotFound(route));
      await page.goto("/catalog/studio");
      if (width === 390)
        await page.getByRole("button", { name: "Blocks", exact: true }).click();
      const open = page.getByRole("button", { name: "+ Server operation" });
      await open.press("Enter");
      const dialog = page.getByRole("dialog");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(dialog.getByLabel("Find an operation")).toBeFocused();
      await page.keyboard.press("Tab");
      const select = dialog.getByLabel("Operation", { exact: true });
      await expect(select).toBeFocused();
      // Search by exact reference so this covers keyboard use even where
      // arrow keys open a native OS menu rather than changing the value.
      await page.keyboard.press("Shift+Tab");
      for (const op of operations) {
        await page.keyboard.press("ControlOrMeta+a");
        await page.keyboard.insertText(op.ref);
        await expect(select).toHaveValue(op.ref);
        await expect(
          dialog.getByText(op.purpose, { exact: true }),
        ).toBeVisible();
        if (op.write)
          await expect(
            dialog.getByText(op.write, { exact: false }),
          ).toBeVisible();
        expect(
          await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth),
        ).toBe(true);
      }
      await page.keyboard.press("Tab");
      await page.keyboard.press("Escape");
      await expect(open).toBeFocused();
      await open.press("Enter");
      await dialog
        .getByRole("button", { name: "Add operation" })
        .press("Enter");
      await expect(
        page.getByRole("button", { name: "Change operation" }),
      ).toBeVisible();
      expect(
        await page
          .locator(".studio-inspector")
          .evaluate((el) => el.scrollWidth <= el.clientWidth),
      ).toBe(true);
    });
  }
