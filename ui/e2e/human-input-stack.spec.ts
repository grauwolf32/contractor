import { expect, test } from "@playwright/test";
import { projectAPI, signInProject } from "./project-api";
import type { components } from "../src/api/generated/public";

test.skip(process.env.CONTRACTOR_UI_STACK !== "1", "Requires the real Server");
test("Owner decision survives two tabs and reload across layouts", async ({
  page,
  context,
}) => {
  await signInProject(page);
  const call = projectAPI(page);
  const project: components["schemas"]["Project"] = JSON.parse(
    await call("/v1/projects", {
      method: "POST",
      key: "decision",
      body: { kind: "project", name: "Report formats" },
      status: 201,
    }),
  );
  const path = "/v1/projects/" + project.projectId;
  const uploaded: components["schemas"]["ArtifactWriteResponse"] = JSON.parse(
    await call(path + "/artifacts/docs/source", {
      method: "PUT",
      match: "*",
      type: "application/json",
      body: JSON.stringify({
        openapi: "3.1.0",
        paths: { "/sample": { get: {} } },
      }),
      status: 201,
    }),
  );
  const create = async (key: string): Promise<{ runId: string }> =>
    JSON.parse(
      await call(path + "/runs", {
        method: "POST",
        key,
        body: {
          workflow: "choose-format@1",
          artifacts: { source: uploaded.artifact },
        },
        status: 202,
      }),
    );
  const { runId } = await create("report");
  const url = "/runs/" + runId;
  const field = page.getByRole("radio", { name: "Markdown" });
  await page.goto(url);
  await expect(field).toBeVisible();
  const second = await context.newPage();
  await second.goto(url);
  await expect(second.getByText("Which report format?")).toBeVisible();
  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate(
      (t) => localStorage.setItem("contractor.theme", t),
      theme,
    );
    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      await page.reload();
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(
        page.getByText("Waiting for your answer").first(),
      ).toBeVisible();
      await expect(field).toBeVisible();
      await expect(page.getByText(/Reply by/)).toBeVisible();
      await expect(
        page.getByRole("button", { name: "Send answer" }),
      ).toBeDisabled();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
    }
  }
  await page.setViewportSize({ width: 390, height: 900 });
  await page.bringToFront();
  await field.focus();
  await page.keyboard.press("Space");
  await expect(field).toBeChecked();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("radio", { name: "Both" })).toBeChecked();
  await page.keyboard.press("Tab");
  const send = page.getByRole("button", { name: "Send answer" });
  await expect(send).toBeFocused();
  const response = page.waitForResponse(
    (r) =>
      r.request().method() === "POST" &&
      r.url().endsWith("/v1" + url + "/input"),
  );
  await page.keyboard.press("Enter");
  expect((await response).status()).toBe(200);
  await expect(page.getByText(/Answer accepted/)).toBeVisible();
  await expect(second.getByText(/Answer accepted/)).toBeVisible();
  for (const tab of [page, second]) {
    await tab.reload();
    await expect(tab.getByText(/Answer accepted/)).toBeVisible();
    await expect(tab.getByRole("button", { name: "Send answer" })).toHaveCount(
      0,
    );
    expect(
      await tab.evaluate(() => JSON.stringify([localStorage, sessionStorage])),
    ).not.toContain("Which report format?");
  }
  const status = async () =>
    JSON.parse(await call("/v1" + url)) as components["schemas"]["RunStatus"];
  await expect.poll(async () => (await status()).state).toBe("succeeded");
  expect(Object.keys((await status()).outputs).sort()).toEqual([
    "diff",
    "report",
  ]);

  // Drop only the response after the real Server has committed. A lifecycle
  // event or the explicit refetch must close the form without a second write.
  const lost = await create("lost-response");
  const inputPath = "/v1/runs/" + lost.runId + "/input";
  let writes = 0;
  await page.route("**" + inputPath, async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    writes++;
    const original = await route.fetch({
      url: route
        .request()
        .url()
        .replace(
          process.env.CONTRACTOR_UI_E2E_API_URL!,
          process.env.CONTRACTOR_UI_E2E_API_DIRECT_URL!,
        ),
    });
    expect(original.status()).toBe(200);
    await route.abort("failed");
  });
  await page.goto("/runs/" + lost.runId);
  await field.check();
  await send.click();
  await expect(page.getByText(/Answer accepted/)).toBeVisible();
  expect(writes).toBe(1);
  await expect(send).toHaveCount(0);

  const signedOut = await create("sign-out");
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/runs/" + signedOut.runId);
  await field.check();
  await page
    .getByRole("navigation", { name: "Primary navigation" })
    .getByRole("button", { name: "Account", exact: true })
    .click();
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(page.getByRole("region", { name: "Sign in" })).toBeVisible();
  await expect(page.getByText("Which report format?")).toHaveCount(0);
  await expect(send).toHaveCount(0);
  expect(
    await page.evaluate(() => JSON.stringify([localStorage, sessionStorage])),
  ).not.toContain("Which report format?");
});
