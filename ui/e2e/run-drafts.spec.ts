import { ARTIFACT_STORAGE_TIMESTAMPS } from "../src/test/builders";
import { expect, test, type Page } from "@playwright/test";

import { project } from "../src/test/builders";
import {
  runRuntimeConfiguration,
  stageContract,
  workflowResource,
  workflowSummary,
} from "../src/test/builders-execution";
import {
  authSession,
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
  mockedAPIOrigin,
} from "./support/mock-api";

const PROJECT_ID = "project_run_draft";
const WORKFLOW_NAME = "draft-workflow";
const WORKFLOW_VERSION = "1";
const WORKFLOW_SELECTOR = `${WORKFLOW_NAME}@${WORKFLOW_VERSION}`;
const previewDigest = "sha256:" + "a".repeat(64);
const timestamp = "2026-09-06T12:00:00Z";

const workflow = workflowResource(WORKFLOW_NAME, WORKFLOW_VERSION, {
  entryStage: "inspect",
  parameters: {
    objective: { required: true },
  },
  inputs: {
    source: { required: true, mediaTypes: ["application/zip"] },
  },
  stages: { inspect: stageContract() },
});

const existingArtifact = {
  canUploadNewVersion: true,
  storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
  artifact: {
    namespace: "sources",
    name: "existing",
    revision: "revision-existing",
  },
  mediaType: "application/zip",
  size: 3,
  current: true,
  frozen: false,
  createdAt: timestamp,
};

const uploadedArtifact = {
  canUploadNewVersion: true,
  storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
  artifact: {
    namespace: "artifacts",
    name: "replacement",
    revision: "revision-uploaded",
  },
  mediaType: "application/zip",
  size: 3,
  current: true,
  frozen: false,
  createdAt: timestamp,
};

async function installFixture(
  page: Page,
  apiOrigin: string,
  options: {
    metadataGate?: Promise<void>;
    optionalInput?: boolean;
  } = {},
) {
  const uploads: Array<{
    path: string;
    headers: Record<string, string>;
    body: Buffer;
  }> = [];
  let uploaded = false;
  await mockAPI(
    page,
    async (route, request, url) => {
      const path = url.pathname;
      if (
        path ===
          `/v1/projects/${PROJECT_ID}/artifacts/sources/existing/metadata` &&
        url.searchParams.get("revision") === "older"
      ) {
        return fulfillJSON(route, {
          ...existingArtifact,
          current: false,
          artifact: { ...existingArtifact.artifact, revision: "older" },
        });
      }
      if (path === "/v1/workflows") {
        await fulfillJSON(route, {
          items: [
            workflowSummary(
              options.optionalInput
                ? {
                    ...workflow,
                    inputs: {
                      source: { ...workflow.inputs.source!, required: false },
                    },
                  }
                : workflow,
            ),
          ],
          page: { hasMore: false },
        });
        return;
      }
      if (
        path === `/v1/workflows/${WORKFLOW_NAME}/versions/${WORKFLOW_VERSION}`
      ) {
        await fulfillJSON(
          route,
          options.optionalInput
            ? {
                ...workflow,
                inputs: {
                  source: { ...workflow.inputs.source, required: false },
                },
              }
            : workflow,
        );
        return;
      }
      if (path === "/v1/artifacts" && request.method() === "GET") {
        await fulfillJSON(route, {
          items: [existingArtifact],
          page: { hasMore: false },
        });
        return;
      }
      if (
        path === `/v1/projects/${PROJECT_ID}/model-selection` &&
        url.searchParams.get("workflow") === WORKFLOW_SELECTOR
      ) {
        return fulfillJSON(route, {
          projectRevision: "1",
          available: true,
          source: "server",
          modelLimits: { local: 1 },
          profiles: { local: { base: ["worker.server"], alternatives: [] } },
          digest: previewDigest,
        });
      }
      if (path === `/v1/projects/${PROJECT_ID}`) {
        await fulfillJSON(
          route,
          project(PROJECT_ID, {
            name: "Run draft workspace",
            description: "In-memory Run draft browser fixture",
          }),
          200,
          { etag: '"1"' },
        );
        return;
      }
      if (
        path === `/v1/projects/${PROJECT_ID}/artifacts` &&
        request.method() === "GET"
      ) {
        await fulfillJSON(route, {
          items: uploaded
            ? [existingArtifact, uploadedArtifact]
            : [existingArtifact],
          page: { hasMore: false },
        });
        return;
      }
      if (
        path === `/v1/projects/${PROJECT_ID}/artifacts/artifacts/replacement` &&
        request.method() === "PUT"
      ) {
        uploads.push({
          path,
          headers: request.headers(),
          body: request.postDataBuffer() ?? Buffer.alloc(0),
        });
        uploaded = true;
        await fulfillJSON(
          route,
          {
            artifact: uploadedArtifact.artifact,
            mediaType: uploadedArtifact.mediaType,
            size: uploadedArtifact.size,
          },
          201,
          { etag: '"revision-uploaded"' },
        );
        return;
      }
      if (
        path ===
          `/v1/projects/${PROJECT_ID}/artifacts/artifacts/replacement/metadata` &&
        uploaded
      ) {
        expect(url.searchParams.get("revision")).toBe("revision-uploaded");
        await options.metadataGate;
        await fulfillJSON(route, uploadedArtifact);
        return;
      }
      if (path === `/v1/projects/${PROJECT_ID}/runs`) {
        await fulfillJSON(route, { items: [], page: { hasMore: false } });
        return;
      }
      await fulfillEmptyPageOrNotFound(
        route,
        `No Run draft fixture for ${request.method()} ${path}`,
      );
    },
    { apiOrigin, session: authSession("draft-owner") },
  );
  return uploads;
}

// Files (/artifacts) has no rail item in V3B: every Library page, the workflow
// page included, links to it from its section tabs, which wrap and stay in
// the page at every width (no Menu drawer needed on phones).
async function leaveForFiles(page: Page): Promise<void> {
  await page
    .getByRole("navigation", { name: "Library sections", exact: true })
    .getByRole("link", { name: "Files", exact: true })
    .click();
  await expect(page).toHaveURL(/\/artifacts$/);
}

for (const optionalInput of [false, true]) {
  test(`replacement metadata blocks Project Run submission for ${optionalInput ? "optional" : "required"} input`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    let releaseMetadata!: () => void;
    const metadataGate = new Promise<void>((resolve) => {
      releaseMetadata = resolve;
    });
    const apiOrigin = mockedAPIOrigin();
    await installFixture(page, apiOrigin, { metadataGate, optionalInput });
    const submissions: Array<{
      artifacts: unknown;
      expectedModelSelectionDigest: string;
    }> = [];
    await page.route(
      `${apiOrigin}/v1/projects/${PROJECT_ID}/runs`,
      async (route) => {
        if (route.request().method() !== "POST") return route.fallback();
        submissions.push(route.request().postDataJSON());
        await route.abort("failed");
      },
    );
    await page.goto(`/projects/${PROJECT_ID}/workflows`);
    await page
      .getByRole("button", { name: `Configure ${WORKFLOW_SELECTOR}` })
      .click();
    await page
      .locator('[name="parameter-objective"]')
      .fill("Use the newly uploaded revision");
    if (optionalInput) {
      await expect(page.locator('[name="artifact-source"]')).toHaveCount(0);
      await page
        .getByRole("button", { name: /Show additional materials/ })
        .click();
    }
    await page
      .locator('[name="artifact-source"]')
      .selectOption("sources/existing@revision-existing");
    const start = page.getByRole("button", {
      name: "Start Project Workflow Run",
      exact: true,
    });
    await expect(start).toBeEnabled();
    await page
      .getByRole("button", { name: "Upload local file for source" })
      .click();
    const upload = page.getByRole("dialog", {
      name: "Upload local file for source",
    });
    await upload.getByLabel("Drop a file here").setInputFiles({
      name: "replacement.zip",
      mimeType: "application/zip",
      buffer: Buffer.from("zip"),
    });
    const metadataRequest = page.waitForRequest((request) =>
      new URL(request.url()).pathname.endsWith(
        "/artifacts/replacement/metadata",
      ),
    );
    await upload.getByRole("button", { name: "Upload and select" }).click();
    await metadataRequest;
    await expect(upload).not.toBeVisible();
    await expect(start).toBeDisabled();
    await start.evaluate((button) =>
      (button as HTMLButtonElement).form?.requestSubmit(),
    );
    expect(submissions).toHaveLength(0);
    releaseMetadata();
    await expect(start).toBeEnabled();
    await start.click();
    await expect.poll(() => submissions.length).toBe(1);
    expect(submissions[0]?.expectedModelSelectionDigest).toBe(previewDigest);
    expect(submissions[0]?.artifacts).toEqual({
      source: uploadedArtifact.artifact,
    });
  });
}

for (const viewport of [
  { width: 1440, height: 1000 },
  { width: 390, height: 844 },
]) {
  test.describe(`${viewport.width}px journeys`, () => {
    test.use({ viewport });

    test("standalone Run draft survives SPA navigation without browser storage", async ({
      page,
    }) => {
      const apiOrigin = mockedAPIOrigin();
      await installFixture(page, apiOrigin);
      await page.goto(
        `/catalog/workflows/${WORKFLOW_NAME}/${WORKFLOW_VERSION}`,
      );
      await page
        .getByRole("button", { name: "Configure Run", exact: true })
        .click();
      await page
        .locator('[name="parameter-objective"]')
        .fill("Resume this Run");
      await page
        .locator('[name="artifact-source"]')
        .selectOption("sources/existing@revision-existing");

      await page.getByRole("button", { name: "Close Run setup" }).click();
      await leaveForFiles(page);
      await page.goBack();
      await page
        .getByRole("button", { name: "Configure Run", exact: true })
        .click();

      await expect(page.locator('[name="parameter-objective"]')).toHaveValue(
        "Resume this Run",
      );
      await expect(page.locator('[name="artifact-source"]')).toHaveValue(
        "sources/existing@revision-existing",
      );
      expect(
        await page.evaluate(() => ({
          local: localStorage.length,
          session: sessionStorage.length,
        })),
      ).toEqual({ local: 0, session: 0 });
    });

    test("ambiguous launch retains exact request identity after leaving the draft", async ({
      page,
    }) => {
      const apiOrigin = mockedAPIOrigin();
      await installFixture(page, apiOrigin);
      const submissions: Array<{ body: unknown; key: string | undefined }> = [];
      await page.route(`${apiOrigin}/v1/runs`, async (route) => {
        const request = route.request();
        if (request.method() !== "POST") return route.fallback();
        submissions.push({
          body: request.postDataJSON(),
          key: request.headers()["idempotency-key"],
        });
        if (submissions.length === 1) return route.abort("failed");
        await fulfillJSON(
          route,
          {
            runId: "run-recovered-draft",
            state: "initializing",
            runtimeLabels: [],
            labels: {},
            runtimeConfiguration: runRuntimeConfiguration(),
          },
          202,
        );
      });
      await page.goto(
        `/catalog/workflows/${WORKFLOW_NAME}/${WORKFLOW_VERSION}`,
      );
      await page
        .getByRole("button", { name: "Configure Run", exact: true })
        .click();
      await page
        .locator('[name="parameter-objective"]')
        .fill("Retain exact submission");
      await page
        .locator('[name="artifact-source"]')
        .selectOption("sources/existing@revision-existing");
      await page.getByRole("button", { name: "Start Workflow Run" }).click();
      await expect(
        page.getByRole("button", { name: "Retry same request" }),
      ).toBeVisible();
      expect(submissions).toHaveLength(1);
      await page.getByRole("button", { name: "Close Run setup" }).click();
      await leaveForFiles(page);
      await page.goBack();
      await page
        .getByRole("button", { name: "Configure Run", exact: true })
        .click();
      await expect(page.locator('[name="parameter-objective"]')).toHaveValue(
        "Retain exact submission",
      );
      expect(submissions).toHaveLength(1);
      await page.getByRole("button", { name: "Retry same request" }).click();
      await expect(page).toHaveURL(/\/runs\/run-recovered-draft$/);
      expect(submissions).toHaveLength(2);
      expect(submissions[1]).toEqual(submissions[0]);
      expect(submissions[0]!.key).toMatch(/^run-ui-[0-9a-f]{32}$/);
    });

    test("Project Run draft survives close and binds a local upload to its source slot", async ({
      page,
    }) => {
      const apiOrigin = mockedAPIOrigin();
      const uploads = await installFixture(page, apiOrigin);
      await page.goto(`/projects/${PROJECT_ID}/workflows`);
      const launcher = page.getByRole("button", {
        name: `Configure ${WORKFLOW_SELECTOR}`,
      });
      await launcher.click();
      let runDialog = page.getByRole("dialog", { name: "Configure Run" });
      await expect(runDialog.getByRole("banner").getByRole("code")).toHaveText(
        WORKFLOW_SELECTOR,
      );
      await runDialog
        .locator('[name="parameter-objective"]')
        .fill("Keep Project setup");
      await expect(runDialog.locator('[name="artifact-source"]')).toHaveValue(
        "sources/existing@revision-existing",
      );
      await expect(
        runDialog.getByRole("button", {
          name: "Confirm input for source",
        }),
      ).toBeVisible();
      await runDialog.getByRole("button", { name: "Close Run setup" }).click();

      const navigation = page.getByRole("navigation", {
        name: "Project sections",
      });
      await navigation
        .getByRole("link", { name: "Settings", exact: true })
        .click();
      await expect(page).toHaveURL(/\/settings$/);
      await navigation
        .getByRole("link", { name: "Workflows", exact: true })
        .click();
      await launcher.click();
      runDialog = page.getByRole("dialog", { name: "Configure Run" });
      await expect(
        runDialog.locator('[name="parameter-objective"]'),
      ).toHaveValue("Keep Project setup");
      await runDialog
        .getByRole("button", { name: "Upload local file for source" })
        .click();
      const uploadDialog = page.getByRole("dialog", {
        name: "Upload local file for source",
      });
      await uploadDialog.getByLabel("Drop a file here").setInputFiles({
        name: "replacement.zip",
        mimeType: "application/zip",
        buffer: Buffer.from("zip"),
      });
      await page.keyboard.press("Escape");
      await expect(uploadDialog).toBeHidden();
      expect(uploads).toHaveLength(0);
      await expect(
        runDialog.locator('[name="parameter-objective"]'),
      ).toHaveValue("Keep Project setup");
      await expect(runDialog.locator('[name="artifact-source"]')).toHaveValue(
        "sources/existing@revision-existing",
      );
      await runDialog
        .getByRole("button", { name: "Upload local file for source" })
        .click();
      await uploadDialog.getByLabel("Drop a file here").setInputFiles({
        name: "replacement.zip",
        mimeType: "application/zip",
        buffer: Buffer.from("zip"),
      });
      await expect(
        uploadDialog.getByLabel("Namespace", { exact: true }),
      ).toHaveValue("artifacts");
      await expect(
        uploadDialog.getByLabel("Namespace", { exact: true }),
      ).toBeDisabled();
      await uploadDialog
        .getByRole("button", { name: "Upload and select" })
        .click();

      await expect(uploadDialog).toBeHidden();
      await expect(runDialog.locator('[name="artifact-source"]')).toHaveValue(
        "artifacts/replacement@revision-uploaded",
      );
      await expect(
        runDialog.getByRole("region", {
          name: "Input review for source",
        }),
      ).toContainText("Confirmed");
      await expect(
        runDialog.locator('[name="parameter-objective"]'),
      ).toHaveValue("Keep Project setup");
      expect(uploads).toHaveLength(1);
      expect(uploads[0]!.headers["if-none-match"]).toBe("*");
      expect(uploads[0]!.headers["x-csrf-token"]).toBe("a".repeat(43));
      expect(uploads[0]!.body.toString()).toBe("zip");

      await runDialog.getByRole("button", { name: "Close Run setup" }).click();
      await launcher.click();
      runDialog = page.getByRole("dialog", { name: "Configure Run" });
      await expect(runDialog.locator('[name="artifact-source"]')).toHaveValue(
        "artifacts/replacement@revision-uploaded",
      );
      await expect(
        runDialog.getByRole("region", {
          name: "Input review for source",
        }),
      ).toContainText("Confirmed");
    });
  });
}

test("material reader carries a historical revision into the project drawer", async ({
  page,
}) => {
  await installFixture(page, mockedAPIOrigin());
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(
    `/projects/${PROJECT_ID}/artifacts/sources/existing?revision=older`,
  );
  await page.getByRole("link", { name: "Run a workflow", exact: true }).click();
  await page
    .getByRole("button", { name: `Configure ${WORKFLOW_SELECTOR}` })
    .click();
  await expect(page.locator('[name="artifact-source"]')).toHaveValue(
    "sources/existing@older",
  );
  await expect(
    page.getByRole("button", { name: "Confirm input for source" }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
});
