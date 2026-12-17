import { test, expect } from "@playwright/test";
import { ARTIFACT_STORAGE_TIMESTAMPS, project } from "../src/test/builders";
import {
  runRuntimeConfiguration,
  runStatus,
  stageContract,
  workflowResource,
  workflowSummary,
} from "../src/test/builders-execution";
import {
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
  mockedAPIOrigin,
} from "./support/mock-api";

const pid = "project_example";
const wf = workflowResource("likec4-from-materials", "2", {
  entryStage: "build",
  inputs: {
    draft: { required: true, mediaTypes: ["text/markdown"] },
    references: {
      required: true,
      materialSet: true,
      mediaTypes: ["text/plain"],
    },
  },
  stages: { build: stageContract() },
});
const files = Array.from({ length: 101 }, (_, i) => ({
  artifact: { namespace: "docs", name: "file-" + i, revision: "revision-" + i },
  storageTimestamps: ARTIFACT_STORAGE_TIMESTAMPS,
  canUploadNewVersion: true,
  mediaType:
    i === 0 ? "text/markdown" : i === 2 ? "application/zip" : "text/plain",
  size: 20,
  current: true,
  frozen: false,
  createdAt: "2026-09-01T10:01:00Z",
}));

for (const theme of ["light", "dark", "black"]) {
  for (const width of [390, 1440]) {
    test(`Project material selection at ${width}px in ${theme}`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 960 });
      await page.addInitScript(
        (t) => localStorage.setItem("contractor.theme", t),
        theme,
      );
      const runs: unknown[] = [];
      let cyclic = true;
      const root = "/v1/projects/" + pid;
      await mockAPI(
        page,
        async (route, request, url) => {
          const path = url.pathname;
          if (path === root)
            return fulfillJSON(route, project(pid), 200, { etag: '"1"' });
          if (path === root + "/model-selection")
            return fulfillJSON(route, {
              projectRevision: "1",
              available: true,
              source: "server",
              modelLimits: { local: 1 },
              profiles: {
                local: { base: ["worker.server"], alternatives: [] },
              },
              digest: "sha256:" + "a".repeat(64),
            });
          if (path === "/v1/workflows")
            return fulfillJSON(route, {
              items: [workflowSummary(wf)],
              page: { hasMore: false },
            });
          if (path === "/v1/workflows/likec4-from-materials/versions/2")
            return fulfillJSON(route, wf);
          if (path === root + "/artifacts") {
            const start = Number(url.searchParams.get("cursor") ?? "0");
            const more = start + 50 < files.length;
            return fulfillJSON(route, {
              items: files.slice(start, start + 50),
              page: more
                ? {
                    hasMore: true,
                    nextCursor: String(cyclic ? 50 : start + 50),
                  }
                : { hasMore: false },
            });
          }
          if (path === root + "/runs" && request.method() === "POST") {
            runs.push(request.postDataJSON());
            return fulfillJSON(
              route,
              {
                runId: "run_materials",
                projectId: pid,
                state: "initializing",
                runtimeLabels: [],
                labels: {},
                runtimeConfiguration: runRuntimeConfiguration(),
              },
              202,
            );
          }
          if (path === "/v1/runs/run_materials")
            return fulfillJSON(
              route,
              runStatus("run_materials", {
                projectId: pid,
                workflow: "likec4-from-materials@2",
                state: "initializing",
              }),
            );
          await fulfillEmptyPageOrNotFound(route);
        },
        { apiOrigin: mockedAPIOrigin() },
      );
      await page.goto("/projects/" + pid + "/workflows");
      const configure = page.getByRole("button", {
        name: "Configure likec4-from-materials@2",
      });
      const retry = page.getByRole("button", { name: /retry/i }).first();
      await expect(retry).toBeVisible();
      await expect(configure).toHaveCount(0);
      cyclic = false;
      await retry.click();
      await configure.click();
      const dialog = page.getByRole("dialog", { name: "Configure Run" });
      await dialog
        .getByRole("button", { name: "Confirm input for draft" })
        .click();
      const add = dialog.getByRole("combobox", { name: /references required/ });
      await expect(add.locator("option")).toHaveCount(100);
      await add.selectOption("docs/file-1@revision-1");
      await dialog
        .getByRole("button", { name: "Confirm input for references" })
        .click();
      await add.selectOption("docs/file-100@revision-100");
      await expect(dialog.getByText("Review 1")).toBeVisible();
      await dialog
        .getByRole("button", { name: /Remove docs\/file-100@/ })
        .click();
      await expect(dialog.getByText("Ready", { exact: true })).toBeVisible();
      await add.selectOption("docs/file-100@revision-100");
      await dialog
        .getByRole("button", { name: "Confirm input for references" })
        .click();
      await expect(dialog.getByText("Ready", { exact: true })).toBeVisible();
      expect(
        await dialog.evaluate((el) => el.scrollWidth - el.clientWidth),
      ).toBeLessThanOrEqual(1);
      expect(runs).toEqual([]);
      await dialog
        .getByRole("button", { name: "Start Project Workflow Run" })
        .click();
      await expect(page).toHaveURL(/\/runs\/run_materials$/);
      expect(runs).toHaveLength(1);
      expect(runs[0]).toMatchObject({
        artifacts: { draft: files[0]!.artifact },
        materialSets: {
          references: expect.arrayContaining([
            files[1]!.artifact,
            files[100]!.artifact,
          ]),
        },
      });
    });
  }
}
