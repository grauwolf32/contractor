import { expect, test } from "@playwright/test";
import { projectAPI, signInProject } from "./project-api";
import type { components } from "../src/api/generated/public";

test.skip(process.env.CONTRACTOR_UI_STACK !== "1", "Requires the real Server");
test("The owner resumes an author on a replacement Runtime", async ({
  page,
  context,
  request,
}) => {
  test.setTimeout(240_000);
  await signInProject(page);
  const call = projectAPI(page);
  const control = async (action: string) => {
    const response = await request.post(
      process.env.CONTRACTOR_UI_E2E_CONTROL_URL + "/" + action,
      {
        headers: {
          Authorization:
            "Bearer " + process.env.CONTRACTOR_UI_E2E_CONTROL_TOKEN,
        },
        timeout: 60_000,
      },
    );
    expect(response.ok(), action).toBeTruthy();
  };
  const project: components["schemas"]["Project"] = JSON.parse(
    await call("/v1/projects", {
      method: "POST",
      key: "river-project",
      body: { kind: "project", name: "River notes" },
      status: 201,
    }),
  );
  const path = "/v1/projects/" + project.projectId;
  const uploaded: components["schemas"]["ArtifactWriteResponse"] = JSON.parse(
    await call(path + "/artifacts/docs/source", {
      method: "PUT",
      match: "*",
      type: "text/plain",
      body: "Rivers run downhill.",
      status: 201,
    }),
  );
  const create = async (key: string): Promise<string> =>
    JSON.parse(
      await call(path + "/runs", {
        method: "POST",
        key,
        body: {
          workflow: "ask-author@1",
          artifacts: { source: uploaded.artifact },
        },
        status: 202,
      }),
    ).runId;
  const status = async (
    id: string,
  ): Promise<components["schemas"]["RunStatus"]> =>
    JSON.parse(await call("/v1/runs/" + id));
  const finish = async (id: string) => {
    await expect
      .poll(async () => (await status(id)).state, { timeout: 100_000 })
      .toBe("succeeded");
    const saved = await status(id);
    expect(Object.keys(saved.outputs)).toEqual(["result"]);
    expect(JSON.stringify(saved)).not.toContain("conversation-");
    return await call("/v1/runs/" + id + "/artifacts/outputs/result");
  };
  const id = await create("question");
  const url = "/runs/" + id;
  const question = "How should the river report be formatted?";
  await page.goto(url);
  await expect(page.getByText(question)).toBeVisible({ timeout: 30_000 });
  expect(Object.keys((await status(id)).outputs)).toHaveLength(0);
  await expect(
    page.getByText("Rivers run downhill.", { exact: true }),
  ).toHaveCount(0);
  const second = await context.newPage();
  await second.goto(url);
  await expect(second.getByText(question)).toBeVisible();
  const baseline = await finish(await create("uninterrupted"));
  expect(baseline).toEqual(
    '# Rivers\n\nRivers run downhill.\n\n{"subject":"Rivers","direction":"downhill"}',
  );
  await control("restart-server");
  await control("replace-author-runtime");
  await page.reload();
  await page.bringToFront();
  await expect(page.getByRole("region", { name: "Sign in" })).toBeVisible();
  await expect(page.getByText(question)).toHaveCount(0);
  await signInProject(page);
  await page.goto(url);
  await expect(page.getByText(question)).toBeVisible();
  const answer = page.getByRole("radio", { name: "Both" });
  await answer.check();
  await control("interrupt-events");
  const accepted = page.waitForResponse(
    (r) =>
      r.request().method() === "POST" &&
      r.url().endsWith("/v1" + url + "/input"),
  );
  await page.getByRole("button", { name: "Send answer" }).click();
  expect((await accepted).status()).toBe(200);
  await expect(page.getByText(/Answer accepted/)).toBeVisible();
  expect(await finish(id)).toEqual(baseline);
  await control("resume-events");
  for (const tab of [page, second]) {
    await tab.reload();
    await expect(tab.getByText(/Answer accepted/)).toBeVisible();
    await expect(tab.getByRole("button", { name: "Send answer" })).toHaveCount(
      0,
    );
    await expect(tab.getByText(question)).toHaveCount(0);
    expect(
      await tab.evaluate(() => JSON.stringify([localStorage, sessionStorage])),
    ).not.toContain(question);
  }
});
