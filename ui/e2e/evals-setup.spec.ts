import metadata from "../../api/testdata/evals/valid/dataset-view.json" with { type: "json" };
import { artifactMetadata } from "../src/test/builders";
import { fulfillJSON, fulfillContent } from "./support/mock-api";
import { expect, test } from "@playwright/test";
import { installEvalFixture } from "./support/evals";

for (const width of [390, 1280]) {
  for (const kind of ["workflow", "audit"]) {
    test(`native ${kind} setup, reload and explicit controls at ${width}px`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 900 });
      const fixture = await installEvalFixture(page);
      await page.goto("/evals/new?project=evaluation-1");
      await page
        .getByLabel("Experiment name", { exact: true })
        .fill(`Browser ${kind}`);
      await page
        .getByLabel("Execution kind", { exact: true })
        .selectOption(kind);
      const label = kind === "audit" ? "Check type" : "Workflow";
      const prefix = kind === "audit" ? "audit" : "trace";
      await page
        .getByLabel(`A ${label} family`, { exact: true })
        .selectOption(`${prefix}-a`);
      await page
        .getByLabel(`B ${label} family`, { exact: true })
        .selectOption(`${prefix}-b`);
      await expect(page.getByLabel("A version", { exact: true })).toHaveValue(
        `${prefix}-a@2`,
      );
      await page
        .getByRole("button", { name: "Next step", exact: true })
        .click();
      await page
        .getByLabel("Dataset revision", { exact: true })
        .selectOption({ label: "Trace examples · r1 · 2 cases" });
      await page
        .getByRole("button", { name: "Select all 2 cases", exact: true })
        .click();
      await page
        .getByRole("button", { name: "Next step", exact: true })
        .click();
      await page
        .getByRole("button", { name: "Add criterion", exact: true })
        .click();
      await page.getByLabel("Repetitions", { exact: true }).fill("2");
      await page
        .getByRole("button", { name: "Next step", exact: true })
        .click();
      await page
        .getByRole("button", { name: "Save draft", exact: true })
        .click();
      await expect(page).toHaveURL(/experiment-1\/setup/);
      await page.reload();
      await expect(
        page.getByLabel("Experiment name", { exact: true }),
      ).toHaveValue(`Browser ${kind}`);
      expect(
        fixture.state.requests.filter((r) => r.path.endsWith("/commands")),
      ).toHaveLength(0);
      await page.getByRole("button", { name: "Prepare", exact: true }).click();
      await expect(
        page.getByText("Verified preparation", { exact: true }),
      ).toBeVisible();
      expect(
        fixture.state.requests
          .filter((r) => r.path.endsWith("/commands"))
          .map((r) => (r.body as { kind: string }).kind),
      ).toEqual(["prepare"]);
      await page.getByRole("button", { name: "Start", exact: true }).click();
      await page
        .getByRole("button", { name: "Confirm start", exact: true })
        .click();
      await expect(
        page.getByRole("button", { name: "Pause", exact: true }),
      ).toBeEnabled();
      await page.getByRole("button", { name: "Cancel", exact: true }).click();
      await page.keyboard.press("Escape");
      await expect(
        page.getByRole("button", { name: "Cancel", exact: true }),
      ).toBeFocused();
      expect(
        fixture.state.requests.some(
          (r) => (r.body as { kind?: string } | undefined)?.kind === "cancel",
        ),
      ).toBe(false);
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= window.innerWidth,
          ),
        )
        .toBe(true);
    });
  }
}

test("lost Start response survives a real page reload", async ({ page }) => {
  const fixture = await installEvalFixture(page, { prepared: true });
  fixture.state.lostCommand = true;
  await page.goto("/evals/experiments/experiment-1/setup");
  await page.getByRole("button", { name: "Start", exact: true }).click();
  await page
    .getByRole("button", { name: "Confirm start", exact: true })
    .click();
  await expect(
    page.getByText("Public API is unavailable", { exact: true }),
  ).toBeVisible();
  await page.reload();
  await expect(
    page.getByText("Start: completed.", { exact: true }),
  ).toBeVisible();
  const requests = fixture.state.requests.filter((r) =>
    r.path.endsWith("/commands"),
  );
  expect(requests).toHaveLength(2);
  expect(requests[1]).toMatchObject({
    key: requests[0]!.key,
    etag: requests[0]!.etag,
    body: requests[0]!.body,
  });
});

test("dataset authoring keeps private review material separate from visible cases and browser storage", async ({
  page,
}) => {
  const fixture = await installEvalFixture(page);
  await page.goto("/evals/datasets?project=evaluation-1");
  await page.getByRole("link", { name: "Create dataset", exact: true }).click();
  await page.getByText("Dataset settings", { exact: true }).click();
  await page.getByLabel("Dataset ID", { exact: true }).fill("browser-cases");
  await page.getByLabel("Dataset name", { exact: true }).fill("Browser cases");
  await page.getByText("Case settings and expected outputs").click();
  await page.getByLabel("Case ID", { exact: true }).fill("case-one");
  await page
    .getByLabel("Case objective", { exact: true })
    .fill("Inspect the retained source");
  await page.getByText("Private human review rubrics", { exact: true }).click();
  await page
    .getByRole("button", { name: "Add human rubric", exact: true })
    .click();
  await page.getByLabel("Review criterion ID", { exact: true }).fill("review");
  await page.getByLabel("Rubric revision", { exact: true }).fill("r1");
  await page
    .getByLabel("Private rubric", { exact: true })
    .fill("PRIVATE_BROWSER_SENTINEL");
  await page
    .getByRole("button", { name: "Save revision", exact: true })
    .click();
  await expect(page.getByText("Browser cases", { exact: true })).toBeVisible();
  const body = fixture.state.requests.find(
    (r) => r.method === "POST" && r.path.endsWith("/eval-datasets"),
  )!.body as { cases: unknown; privateChecks: unknown };
  expect(JSON.stringify(body.cases)).not.toContain("PRIVATE_BROWSER_SENTINEL");
  expect(JSON.stringify(body.privateChecks)).toContain(
    "PRIVATE_BROWSER_SENTINEL",
  );
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain(
    "PRIVATE_BROWSER_SENTINEL",
  );
});

for (const width of [1440, 390]) {
  test(`Eval inputs can be inspected, cancelled and pinned at ${width}px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 844 });
    await installEvalFixture(page);
    const text = "Retained case input";
    const item = artifactMetadata("fixtures", "orders.txt", {
      mediaType: "text/plain",
      size: text.length,
    });
    await page.route("**/v1/projects/evaluation-1/artifacts*", (r) =>
      fulfillJSON(r, { items: [item], page: { hasMore: false } }),
    );
    await page.route("**/v1/artifacts?*", (r) =>
      fulfillJSON(r, { items: [item], page: { hasMore: false } }),
    );
    await page.route("**/artifacts/fixtures/orders.txt?*", (r) =>
      fulfillContent(r, text, "text/plain"),
    );
    await page.goto("/evals/datasets?project=evaluation-1");
    await page.getByRole("link", { name: "Create dataset" }).click();
    const role = page.getByLabel("Input role", { exact: true });
    await role.fill("source");
    const choose = page.getByRole("button", {
      name: "Choose material",
      exact: true,
    });
    await choose.click();
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("searchbox").fill("nothing here");
    await expect(dialog.getByText("No matching materials")).toBeVisible();
    await dialog.getByRole("searchbox").fill("orders");
    const row = dialog.getByRole("button", { name: "fixtures/orders.txt@r1" });
    await row.click();
    await expect(dialog.getByText(text, { exact: true })).toBeVisible();
    await expect(
      dialog.getByRole("link", { name: "Open full page" }),
    ).toHaveAttribute(
      "href",
      "/evals/workspaces/evaluation-1/artifacts/fixtures/orders.txt?revision=r1",
    );
    await dialog.getByRole("button", { name: "Cancel" }).click();
    await expect(role).toHaveValue("source");
    await expect(
      page.getByRole("button", { name: "Remove input source" }),
    ).toHaveCount(0);
    await choose.click();
    await dialog.getByLabel("Input source").selectOption("user");
    await row.click();
    await expect(
      dialog.getByRole("link", { name: "Open full page" }),
    ).toHaveAttribute("href", "/artifacts/fixtures/orders.txt?revision=r1");
    await dialog
      .getByRole("button", { name: "Use input", exact: true })
      .click();
    await expect(
      page.getByRole("button", { name: "Remove input source" }),
    ).toBeVisible();
    await expect(dialog).toHaveCount(0);
  });
}

test("a mobile reader restores its case and carries the exact dataset into setup", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const fixture = await installEvalFixture(page);
  const extra = {
    ...metadata,
    datasetId: "finance",
    name: "Invoice review",
    caseCount: 24,
  };
  const cases = Array.from({ length: 24 }, (_, i) => ({
    ...fixture.state.dataset.cases[0]!,
    id: "invoice-" + (i + 1),
  }));
  const finished = { hasMore: false, nextCursor: null };
  await page.route("**/v1/projects/evaluation-1/eval-datasets?*", (r) => {
    const more = new URL(r.request().url()).searchParams.has("cursor");
    return fulfillJSON(r, {
      items: [more ? extra : metadata],
      page: more ? finished : { hasMore: true, nextCursor: "next" },
    });
  });
  await page.route("**/eval-datasets/finance/revisions/r1/cases?*", (r) => {
    const more = new URL(r.request().url()).searchParams.has("cursor");
    return fulfillJSON(r, {
      items: more ? cases.slice(12) : cases.slice(0, 12),
      page: more ? finished : { hasMore: true, nextCursor: "next" },
    });
  });
  await page.goto("/evals/datasets?project=evaluation-1");
  await page.getByRole("link", { name: /Invoice review r1/ }).click();
  const list = page.getByRole("navigation", { name: "Dataset cases" });
  await expect(list.getByRole("link")).toHaveCount(24);
  const row = list.getByRole("link", { name: /Invoice 22 / });
  await row.scrollIntoViewIfNeeded();
  const top = await row.evaluate((el) => el.getBoundingClientRect().top);
  await row.click();
  const heading = page.getByRole("heading", { name: "Invoice 22" });
  await expect(heading).toBeFocused();
  await expect(list).toBeHidden();
  await page.getByRole("link", { name: "Back to cases" }).click();
  await expect(row).toBeFocused();
  await expect
    .poll(() =>
      row.evaluate((el) => Math.round(el.getBoundingClientRect().top)),
    )
    .toBeCloseTo(Math.round(top), -1);
  await row.click();
  await page.reload();
  await expect(heading).toBeVisible();
  await page.getByRole("link", { name: "Use revision" }).click();
  await page.getByRole("button", { name: /Cases and inputs/ }).click();
  const pin = page.getByLabel("Dataset revision", { exact: true });
  await expect(pin.locator("option:checked")).toHaveText(
    "Invoice review · r1 · 24 cases",
  );
  await pin.selectOption({ label: "Trace examples · r1 · 2 cases" });
  await expect(
    page.getByRole("button", { name: "Select all 2 cases" }),
  ).toBeVisible();
});
