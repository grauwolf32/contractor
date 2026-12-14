import { expect, test } from "@playwright/test";
import { installEvalFixture } from "./support/evals";

for (const width of [390, 1280]) {
  test(`Evals layout and authoring at ${width}px`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 900 });
    const fixture = await installEvalFixture(page);
    fixture.state.experiment.draft!.variants.reverse();
    fixture.state.experiment.diagnostics = [
      {
        code: "eval_pin_mismatch",
        field: "modelPolicy",
        recovery: "edit_draft",
      },
    ];
    await page.goto("/evals");
    await expect(
      page.getByRole("heading", { name: "Experiments", exact: true }),
    ).toBeVisible();
    await expect(
      page.getByRole("link", { name: "New experiment", exact: true }),
    ).toBeVisible();
    const workspace = page.getByLabel("Evaluation workspace", { exact: true });
    await expect(workspace).toBeVisible();
    await workspace.selectOption("evaluation-1");
    await expect(page).toHaveURL(/projectId=evaluation-1/);
    await expect(
      page.getByRole("link", { name: "Trace instructions", exact: true }),
    ).toBeVisible();
    await workspace.selectOption("");
    await expect(page).not.toHaveURL(/projectId=/);
    await page.screenshot({
      path: info.outputPath(`list-${width}.png`),
      fullPage: true,
    });
    await page.goto("/evals/experiments/experiment-1/setup");
    await expect(
      page.getByLabel("Experiment name", { exact: true }),
    ).toBeVisible();
    await expect(page.getByRole("alert")).toContainText(
      "Preparation needs attention",
    );
    await expect(page.getByLabel("A version", { exact: true })).toHaveValue(
      "trace-a@1",
    );
    const sections = page.getByLabel("Experiment section", { exact: true });
    if (width === 390) {
      await expect(sections).toBeVisible();
      await expect(
        page.getByRole("navigation", {
          name: "Experiment sections",
          exact: true,
        }),
      ).not.toBeVisible();
    } else {
      await expect(sections).not.toBeVisible();
    }
    await page.screenshot({
      path: info.outputPath(`setup-${width}.png`),
      fullPage: true,
    });
    await expect
      .poll(() =>
        page.evaluate(
          () => document.documentElement.scrollWidth <= window.innerWidth,
        ),
      )
      .toBe(true);
    await expect(
      page.getByRole("button", { name: "Save draft", exact: true }),
    ).toBeDisabled();
    await page.getByText("Execution settings", { exact: true }).first().click();
    const labels = page.getByLabel("A runtime labels", { exact: true });
    await labels.fill("");
    await labels.pressSequentially("linux, gpu");
    await expect(labels).toHaveValue("linux, gpu");
    await expect(
      page.getByRole("button", { name: "Prepare", exact: true }),
    ).toBeDisabled();
    await page.getByRole("button", { name: "Save draft", exact: true }).click();
    await expect(
      page.getByRole("button", { name: "Prepare", exact: true }),
    ).toBeEnabled();
    expect(
      fixture.state.experiment.draft!.variants.find((v) => v.id === "a")!
        .runtimeLabels,
    ).toEqual(["linux", "gpu"]);
    if (width === 390) {
      await sections.selectOption("/evals/experiments/experiment-1/overview");
    } else {
      await page.getByRole("link", { name: "Overview", exact: true }).click();
    }
    await expect(page).toHaveURL(/experiment-1\/overview$/);
  });
}

test("Experiment preview keeps collection links and workspace in reach", async ({
  page,
}, info) => {
  await page.addInitScript(() =>
    localStorage.setItem("contractor.theme", "dark"),
  );
  await installEvalFixture(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/evals?experiment=experiment-1");
  const pane = page.getByRole("region", { name: "Experiments", exact: true });
  const nav = pane.getByRole("navigation", { name: "Evaluation collections" });
  const list = nav.getByRole("link", { name: "All experiments" });
  const board = nav.getByRole("link", { name: "Leaderboard" });
  const workspace = pane.getByRole("combobox", {
    name: "Evaluation workspace",
  });
  await expect(board).toHaveAttribute(
    "href",
    "/evals/leaderboard?experiment=experiment-1",
  );
  await expect(list).toHaveAttribute("aria-current", "location");
  await expect(workspace).toBeVisible();
  await workspace.selectOption("evaluation-1");
  await expect(list).toHaveAttribute("href", "/evals?projectId=evaluation-1");
  await expect(
    pane.getByRole("link", { name: "Trace instructions" }),
  ).toBeVisible();
  for (const width of [1440, 1024, 821]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(workspace).toBeVisible();
    const [title, action, a, b, picker] = await Promise.all([
      pane.getByRole("heading", { name: "Experiments" }).boundingBox(),
      pane.getByRole("link", { name: "New experiment" }).boundingBox(),
      list.boundingBox(),
      board.boundingBox(),
      workspace.boundingBox(),
    ]);
    expect(title!.y).toBeLessThan(action!.y + action!.height);
    expect(action!.y).toBeLessThan(title!.y + title!.height);
    expect(a!.y).toBe(b!.y);
    expect(a!.x + a!.width).toBeLessThan(b!.x);
    expect(b!.y + b!.height).toBeLessThanOrEqual(picker!.y);
    expect(await pane.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
      true,
    );
    const box = (await pane.boundingBox())!;
    await page.screenshot({
      clip: { ...box, height: 300 },
      path: info.outputPath(`experiments-${width}.png`),
      animations: "disabled",
    });
  }
  await list.click();
  await expect(page).toHaveURL(/\/evals\?projectId=evaluation-1$/);
  await expect(
    page.getByLabel("Evaluation workspace", { exact: true }),
  ).toHaveValue("evaluation-1");
});
