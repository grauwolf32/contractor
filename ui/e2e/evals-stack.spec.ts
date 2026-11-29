import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parse, stringify } from "yaml";
import { expect, test, type Page } from "@playwright/test";
import type { EvalExperiment } from "../src/api/evals";

const enabled = process.env.CONTRACTOR_UI_EVAL_STACK === "1";
test.skip(!enabled, "The disposable managed Evals process stack is required");
const directory = process.env.CONTRACTOR_EVAL_FIXTURE_DIR ?? "";
const apiURL = process.env.CONTRACTOR_UI_E2E_API_URL ?? "";

test.afterEach(async ({ page }, info) => {
  if (info.status !== info.expectedStatus) {
    console.log(
      "Managed Evals failure page:",
      await page.locator("body").innerText(),
    );
  }
});

async function get<T>(page: Page, resource: string): Promise<T> {
  return page.evaluate(
    async ({ origin, resource }) => {
      const response = await fetch(origin + resource, {
        credentials: "include",
      });
      if (!response.ok) throw new Error(`GET ${resource}: ${response.status}`);
      return response.json();
    },
    { origin: apiURL, resource },
  );
}

async function signIn(page: Page) {
  await page.goto("/evals");
  await authenticate(page);
}

async function authenticate(page: Page) {
  await page
    .getByLabel("Username")
    .fill(process.env.CONTRACTOR_UI_E2E_USERNAME!);
  await page
    .getByLabel("Password")
    .fill(process.env.CONTRACTOR_UI_E2E_PASSWORD!);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page.getByLabel("Username", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("main")).toBeVisible();
}

async function publishNativeWorkflowVariants(
  page: Page,
  info: import("@playwright/test").TestInfo,
) {
  for (const arm of ["a", "b"]) {
    const original = await readFile(
      path.join(directory, "configs", "workflows", `eval-copy-${arm}.yaml`),
      "utf8",
    );
    await page.goto("/catalog/studio");
    await page
      .getByRole("button", { name: "Import YAML", exact: true })
      .click();
    await page.getByLabel("Paste YAML").fill(original);
    await page.getByRole("button", { name: "Load draft", exact: true }).click();
    if (arm === "a") {
      await page.getByRole("button", { name: "Publish", exact: true }).click();
      await expect(page.getByRole("alert")).toBeVisible();
      await expect(page.getByLabel("Name", { exact: true })).toHaveValue(
        "eval-copy-a",
      );
    }
    await page
      .getByLabel("Name", { exact: true })
      .fill(`eval-published-${arm}`);
    await page.getByLabel("Name", { exact: true }).press("Tab");
    await page.getByRole("button", { name: "Publish", exact: true }).click();
    await expect(
      page.getByRole("link", { name: "Open published version" }),
    ).toBeVisible();
    const resource = await get<{ ref: { name: string; version: string } }>(
      page,
      `/v1/workflows/eval-published-${arm}/versions/1`,
    );
    expect(resource.ref).toEqual({
      name: `eval-published-${arm}`,
      version: "1",
    });
    if (arm === "a")
      for (const width of [390, 1440])
        for (const theme of ["light", "dark", "black"]) {
          await page.setViewportSize({ width, height: 1000 });
          await page.evaluate(
            (theme) => (document.documentElement.dataset.theme = theme),
            theme,
          );
          await expect(
            page.getByRole("link", { name: "Open published version" }),
          ).toBeVisible();
          expect(
            await page.evaluate(
              () => document.documentElement.scrollWidth <= innerWidth,
            ),
          ).toBe(true);
          await page.screenshot({
            path: info.outputPath(`publication-${width}-${theme}.png`),
            fullPage: true,
          });
        }
  }
  await page.goto("/evals");
}

// Publish another version after preparation; the existing immutable plan must
// remain exact rather than following the catalog's newest family member.
async function publishLaterVersion(page: Page) {
  const document = parse(
    await readFile(
      path.join(directory, "configs", "workflows", "eval-copy-a.yaml"),
      "utf8",
    ),
  );
  document.metadata.name = "eval-published-a";
  document.metadata.version = "2";
  const manifestYaml = stringify(document);
  const status = await page.evaluate(
    async ({ apiURL, manifestYaml }) => {
      const session = await (
        await fetch(apiURL + "/v1/auth/session", { credentials: "include" })
      ).json();
      return (
        await fetch(apiURL + "/v1/workflows", {
          method: "POST",
          credentials: "include",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": session.csrfToken,
            "Idempotency-Key": "publish-later-eval-version",
          },
          body: JSON.stringify({ manifestYaml }),
        })
      ).status;
    },
    { apiURL, manifestYaml },
  );
  expect(status).toBe(201);
}

async function authorWorkflowCases(page: Page) {
  await page.getByText("Dataset settings", { exact: true }).click();
  await page.getByLabel("Dataset ID", { exact: true }).fill("release-workflow");
  await page
    .getByLabel("Dataset name", { exact: true })
    .fill("Release workflow");
  for (const [index, identifier] of ["case-one", "case-two"].entries()) {
    if (index) {
      await page.getByRole("button", { name: "Add case", exact: true }).click();
      await expect(page.getByLabel("Case objective").last()).toBeFocused();
    }
    const editor = page.locator("[data-case]:visible");
    await editor.getByText("Case settings and expected outputs").click();
    await editor.getByLabel("Case ID", { exact: true }).fill(identifier);
    await editor
      .getByLabel("Case objective", { exact: true })
      .fill("Inspect retained fixture");
    await editor.getByLabel("Input role", { exact: true }).fill("source");
    await editor
      .getByRole("button", { name: "Choose material", exact: true })
      .click();
    const chooser = page.getByRole("dialog", { name: "Choose input · source" });
    await chooser
      .getByRole("button", { name: /^eval-fixtures\/plain-source@/ })
      .click();
    await chooser
      .getByRole("button", { name: "Use input", exact: true })
      .click();
    await expect(chooser).toHaveCount(0);
    await expect(
      editor.getByRole("button", { name: "Remove input source" }),
    ).toBeVisible();
    await editor.getByLabel("Output role", { exact: true }).fill("report");
    await editor
      .getByLabel("Output media types", { exact: true })
      .fill("text/plain");
    await editor
      .getByRole("button", { name: "Add output role", exact: true })
      .click();
  }
  await page.getByText("Private human review rubrics", { exact: true }).click();
  await page
    .getByRole("button", { name: "Add human rubric", exact: true })
    .click();
  await page.getByLabel("Review criterion ID", { exact: true }).fill("review");
  await page.getByLabel("Rubric revision", { exact: true }).fill("r1");
  await page
    .getByLabel("Private rubric", { exact: true })
    .fill("PRIVATE_MANAGED_EVAL_RELEASE_TRUTH");
}

test("real native setup, restart, exact evidence and review; independent external inspection", async ({
  page,
  request,
}, info) => {
  test.setTimeout(720_000);
  await signIn(page);
  if (process.env.CONTRACTOR_EVAL_EXTERNAL_ONLY === "1") {
    const evidence = JSON.parse(
      await readFile(path.join(directory, "external-evidence.json"), "utf8"),
    ) as {
      experiments: Record<string, { experimentId: string }>;
    };
    for (const [kind, experiment] of Object.entries(evidence.experiments)) {
      for (const width of [390, 1280]) {
        await page.setViewportSize({ width, height: 900 });
        await page.goto(
          `/evals/experiments/${experiment.experimentId}/comparison?filter=all`,
        );
        await expect(page.getByText(/Externally controlled/)).toBeVisible();
        await expect(
          page.getByRole("heading", {
            name: "Token distribution",
            exact: true,
          }),
        ).toBeVisible();
        await expect(
          page.getByRole("button", { name: "Start", exact: true }),
        ).toHaveCount(0);
        await expect(
          page.getByRole("link", { name: "case-one / sample 1", exact: true }),
        ).toBeVisible();
        await page.screenshot({
          path: info.outputPath(`external-${kind}-${width}.png`),
          fullPage: true,
        });
      }
    }
    return;
  }
  await publishNativeWorkflowVariants(page, info);
  const fixture = JSON.parse(
    await readFile(path.join(directory, "fixture.json"), "utf8"),
  ) as {
    projectId: string;
    datasets: Record<string, { file: string }>;
  };
  const evidence: Record<string, unknown> = {};
  for (const kind of ["workflow", "audit"] as const) {
    await page.setViewportSize({
      width: kind === "workflow" ? 390 : 1280,
      height: 900,
    });
    await page.goto(`/evals/datasets?project=${fixture.projectId}`);
    await page
      .getByRole("link", {
        name: kind === "workflow" ? "Create dataset" : "Import JSON",
        exact: true,
      })
      .click();
    if (kind === "workflow") await authorWorkflowCases(page);
    else {
      await page
        .getByLabel("Dataset document", { exact: true })
        .setInputFiles(fixture.datasets[kind]!.file);
      await page
        .getByRole("checkbox", { name: /Include private assessment rubrics/ })
        .check();
    }
    await page
      .getByRole("button", {
        name: kind === "workflow" ? "Save revision" : "Import revision",
        exact: true,
      })
      .click();
    const revision = page.getByRole("region", { name: "Dataset revision" });
    await expect(
      revision.getByRole("heading", { name: `Release ${kind}`, exact: true }),
    ).toBeVisible();
    const saved = new URL(page.url()).searchParams;
    expect(saved.get("dataset")).toBe(`release-${kind}`);
    expect(saved.get("revision")).toBeTruthy();
    await revision.getByRole("link", { name: "Use revision" }).click();
    await page
      .getByLabel("Experiment name", { exact: true })
      .fill(`Native release ${kind}`);
    await page.getByLabel("Execution kind", { exact: true }).selectOption(kind);
    for (const arm of ["A", "B"]) {
      await page
        .getByLabel(
          `${arm} ${kind === "workflow" ? "Workflow" : "Check type"} family`,
          { exact: true },
        )
        .selectOption(
          `eval-${kind === "workflow" ? "published" : "audit"}-${arm.toLowerCase()}`,
        );
      if (kind === "workflow") {
        const variant = page.locator(`.eval-arm-${arm.toLowerCase()}`);
        await variant
          .getByText("Input/output mapping and parameters", { exact: true })
          .click();
        await variant
          .getByRole("button", {
            name: `Add ${arm.toLowerCase()} output mapping`,
            exact: true,
          })
          .click();
        await variant
          .getByLabel(`${arm} output mapping name 1`, { exact: true })
          .fill("report");
        await variant
          .getByLabel(`${arm} output mapping value 1`, { exact: true })
          .fill("result");
      }
    }
    await page.getByRole("button", { name: "Next step", exact: true }).click();
    await expect(
      page
        .getByLabel("Dataset revision", { exact: true })
        .locator("option:checked"),
    ).toHaveText(`Release ${kind} · ${saved.get("revision")} · 2 cases`);
    await page
      .getByRole("button", { name: "Select all 2 cases", exact: true })
      .click();
    await page.getByRole("button", { name: "Next step", exact: true }).click();
    await page
      .getByRole("button", { name: "Add criterion", exact: true })
      .click();
    await page
      .getByRole("button", { name: "Add criterion", exact: true })
      .click();
    const human = page.locator(".eval-check").nth(1);
    await human.getByLabel("Criterion ID", { exact: true }).fill("review");
    await human
      .getByLabel("Evaluator", { exact: true })
      .selectOption("human-review@1");
    await human
      .getByLabel("Pinned rubric revision", { exact: true })
      .fill("r1");
    if (kind === "workflow") {
      await page
        .getByRole("button", { name: "Add criterion", exact: true })
        .click();
      const media = page.locator(".eval-check").nth(2);
      await media
        .getByLabel("Criterion ID", { exact: true })
        .fill("report-media");
      await media
        .getByLabel("Evaluator", { exact: true })
        .selectOption("media-type@1");
      await media
        .getByLabel("Checked output role", { exact: true })
        .fill("report");
      await media
        .getByLabel("Required media type", { exact: true })
        .fill("text/plain");
    }
    await page.getByLabel("Repetitions", { exact: true }).fill("2");
    await page.getByRole("button", { name: "Next step", exact: true }).click();
    await page.getByRole("button", { name: "Save draft", exact: true }).click();
    await expect(page).toHaveURL(/\/experiments\/[^/]+\/setup/);
    const experimentId = new URL(page.url()).pathname.split("/")[3]!;
    const experimentPath = `/v1/eval-experiments/${experimentId}`;
    await page.reload();
    await page.getByRole("button", { name: "Prepare", exact: true }).click();
    await expect(
      page.getByText("Verified preparation", { exact: true }),
    ).toBeVisible({ timeout: 60_000 });
    const prepared = await get<EvalExperiment>(page, experimentPath);
    expect(prepared.expectedMembers).toBe(8);
    expect(prepared.state).toBe("ready");
    if (kind === "workflow") {
      await publishLaterVersion(page);
      const afterPublication = await get<EvalExperiment>(page, experimentPath);
      expect(afterPublication.planSha256).toBe(prepared.planSha256);
      expect(afterPublication.state).toBe("ready");
    }
    let dropped = false;
    await page.route(`**${experimentPath}/commands`, async (route) => {
      if (!dropped && route.request().postDataJSON()?.kind === "start") {
        const response = await route.fetch({
          url: route
            .request()
            .url()
            .replace(apiURL, process.env.CONTRACTOR_UI_E2E_API_DIRECT_URL!),
        });
        expect(response.status()).toBe(202);
        dropped = true;
        await route.abort("connectionclosed");
      } else await route.continue();
    });
    await page.getByRole("button", { name: "Start", exact: true }).click();
    await page
      .getByRole("button", { name: "Confirm start", exact: true })
      .click();
    await expect(
      page.getByText("Public API is unavailable", { exact: true }),
    ).toBeVisible();
    await expect
      .poll(
        async () => (await get<EvalExperiment>(page, experimentPath)).startedAt,
        { timeout: 30_000 },
      )
      .not.toBeNull();
    const beforeRestart = await get<EvalExperiment>(page, experimentPath);
    const restarted = await request.post(
      `${process.env.CONTRACTOR_UI_E2E_CONTROL_URL}/restart-server`,
      {
        headers: {
          Authorization: `Bearer ${process.env.CONTRACTOR_UI_E2E_CONTROL_TOKEN}`,
        },
      },
    );
    expect(restarted.status(), await restarted.text()).toBe(204);
    await page.reload();
    await authenticate(page);
    await expect
      .poll(
        async () => (await get<EvalExperiment>(page, experimentPath)).state,
        { timeout: 420_000, intervals: [500, 1000, 2000] },
      )
      .toBe("finished");
    const finished = await get<EvalExperiment>(page, experimentPath);
    expect(finished.planSha256).toBe(prepared.planSha256);
    expect(finished.startedAt).toBe(beforeRestart.startedAt);
    expect(finished.deadlineAt).toBe(beforeRestart.deadlineAt);
    await page.goto(`/evals/experiments/${experimentId}/comparison?filter=all`);
    await page
      .getByRole("link", { name: "case-one / sample 1", exact: true })
      .click();
    await page.getByRole("button", { name: "Review A", exact: true }).click();
    await page
      .getByLabel("Decision for review", { exact: true })
      .selectOption("pass");
    await page
      .getByLabel("Reason for review", { exact: true })
      .fill("Verified deterministic process evidence");
    await page
      .getByRole("button", { name: "Save and select assessment", exact: true })
      .click();
    await expect(
      page.getByRole("heading", { name: "Review result", exact: true }),
    ).toHaveCount(0);
    await page.getByRole("link", { name: "← Comparison", exact: true }).click();
    await expect(page).toHaveURL(/filter=all/);
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 900 });
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= window.innerWidth,
          ),
        )
        .toBe(true);
      await page.screenshot({
        path: info.outputPath(`native-${kind}-${width}.png`),
        fullPage: true,
      });
    }
    const report = await get(page, experimentPath + "/report");
    expect(JSON.stringify(report)).not.toContain(
      "PRIVATE_MANAGED_EVAL_RELEASE_TRUTH",
    );
    evidence[kind] = {
      experimentId,
      expectedMembers: 8,
      planSha256: finished.planSha256,
      report,
    };
    await page.unroute(`**${experimentPath}/commands`);
  }
  await writeFile(
    path.join(directory, "native-evidence.json"),
    JSON.stringify(evidence),
  );
});
