import { expect, test } from "@playwright/test";

import type { RuntimeLabelBinding } from "../src/api/operations";
import {
  operationsSnapshot,
  runRuntimeConfiguration,
  runStatus,
  stageAttempt,
  workflowResource,
  workflowSummary,
} from "../src/test/builders-execution";
import {
  fulfillEmptyPageOrNotFound,
  fulfillJSON,
  mockAPI,
} from "./support/mock-api";

test.use({ trace: "off" });

const digest = `sha256:${"a".repeat(64)}`;
const workflow = workflowResource("mcp-browser", "1", {
  parameters: { question: { required: true } },
  mcpRequirements: {
    required: true,
    totalConsumers: 1,
    truncated: false,
    consumers: [
      { stage: "execute", logicalAgent: "analyst", tools: ["docs-lookup"] },
    ],
  },
});
const failedWorkflow = workflowResource("mcp-browser-failed", "1", {
  mcpRequirements: workflow.mcpRequirements,
});
const failedRun = runStatus("run-mcp-preparation", {
  workflow: "mcp-browser-failed@1",
  state: "failed",
  runtimeLabels: ["zz-docs"],
  runtimeConfiguration: {
    ...runRuntimeConfiguration(),
    labels: [
      {
        label: "zz-docs",
        bindingRevision: "1",
        config: { name: "docs", version: "1", digest },
      },
    ],
  },
  attempts: [
    stageAttempt("mcp-preparation", {
      state: "interrupted",
      terminalAt: "2026-12-19T00:00:00Z",
      termination: {
        outcome: "interrupted",
        code: "allocation_preparation_failed",
        message: "MCP preparation failed (authentication_failed)",
        retryable: false,
        phase: "preparing",
        occurredAt: "2026-12-19T00:00:00Z",
      },
    }),
  ],
});
function label(name: string, configured = false): RuntimeLabelBinding {
  return {
    label: name,
    config: configured
      ? { name: "docs", version: "1", digest }
      : {
          name: "contractor-empty",
          version: "1",
          digest:
            "sha256:80a1754c01f8443c29fdc8f650a2254b2461694819918b204a55a7ad3425dc5f",
        },
    revision: "1",
    createdBy: "browser",
    updatedBy: "browser",
    createdAt: "2026-12-19T00:00:00Z",
    updatedAt: "2026-12-19T00:00:00Z",
    summary: {
      mcp: configured
        ? { state: "configured", valueDigest: digest }
        : { state: "absent" },
      otherSections: [],
    },
  };
}
const labels = [
  ...Array.from({ length: 199 }, (_, i) =>
    label(`a-${String(i).padStart(3, "0")}`),
  ),
  label("default"),
  label("zz-docs", true),
];

for (const width of [390, 1440])
  for (const theme of ["light", "dark", "black"] as const) {
    test(`MCP setup preserves a Run draft at ${width}px in ${theme}`, async ({
      page,
    }, testInfo) => {
      await page.setViewportSize({ width, height: 1000 });
      await page.addInitScript(
        (value) => localStorage.setItem("contractor.theme", value),
        theme,
      );
      let labelPages = 0;
      let connectionChanged = false;
      const calls: string[] = [];
      await mockAPI(page, async (route, request, url) => {
        calls.push(url.pathname);
        if (url.pathname === "/v1/workflows/mcp-browser/versions/1")
          return fulfillJSON(route, workflow);
        if (url.pathname === "/v1/workflows/mcp-browser-failed/versions/1")
          return fulfillJSON(route, failedWorkflow);
        if (url.pathname === "/v1/runs/run-mcp-preparation")
          return fulfillJSON(route, failedRun);
        if (url.pathname === "/v1/runs/run-mcp-preparation/repeat-draft")
          return fulfillJSON(route, {
            sourceRunId: failedRun.runId,
            authority: "ordinary",
            workflow: failedWorkflow.ref,
            notices: [
              {
                code: "runtime_binding_changed",
                severity: "warning",
                field: "runtimeLabels.zz-docs",
                message:
                  "The docs connection now uses binding revision 2. Review it for this new Run.",
              },
            ],
            draft: {
              parameters: {},
              runtimeLabels: ["zz-docs"],
              labels: {},
              inputs: {},
            },
          });
        if (url.pathname === "/v1/workflows")
          return fulfillJSON(route, {
            items: [workflowSummary(workflow)],
            page: { hasMore: false },
          });
        if (url.pathname === "/v1/operations/runtime-labels") {
          labelPages++;
          const start = Number(url.searchParams.get("cursor") ?? "0");
          const next = Math.min(start + 50, labels.length);
          return fulfillJSON(route, {
            items: labels.slice(start, next).map((binding) =>
              connectionChanged && binding.label === "zz-docs"
                ? {
                    ...binding,
                    revision: "2",
                    config: {
                      ...binding.config,
                      version: "2",
                      digest: `sha256:${"b".repeat(64)}`,
                    },
                    summary: {
                      ...binding.summary,
                      mcp: {
                        state: "configured",
                        valueDigest: `sha256:${"b".repeat(64)}`,
                      },
                    },
                  }
                : binding,
            ),
            page:
              next < labels.length
                ? { hasMore: true, nextCursor: String(next) }
                : { hasMore: false },
          });
        }
        if (url.pathname === "/v1/operations/snapshot")
          return fulfillJSON(route, operationsSnapshot());
        if (request.method() !== "GET")
          throw new Error(
            "This read-only browser case must not submit a mutation",
          );
        return fulfillEmptyPageOrNotFound(route);
      });
      await page.goto("/catalog/workflows/mcp-browser/1");
      await page
        .getByRole("button", { name: "Configure Run", exact: true })
        .click();
      await page
        .locator('[name="parameter-question"]')
        .fill("Retain this documentation question");
      await expect(
        page.getByRole("option", { name: "zz-docs" }),
      ).toBeAttached();
      await page.getByLabel("Tool connection").selectOption("zz-docs");
      expect(labelPages).toBe(5);
      await expect(
        page.getByText("Connection configured by zz-docs."),
      ).toBeVisible();
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      await page.getByLabel("Tool connection").focus();
      await page.keyboard.press("Tab");
      await expect(
        page.getByRole("link", { name: "Set up a connection in Operations" }),
      ).toBeFocused();
      await page.keyboard.press("Enter");
      const dialog = page.getByRole("dialog", {
        name: "Create Runtime credential",
      });
      await expect(dialog).toBeVisible();
      await expect(dialog.getByLabel("Runtime credential ID")).toBeFocused();
      await dialog.getByLabel("Runtime credential ID").fill("docs-key");
      await dialog
        .getByLabel("Approved MCP endpoint")
        .fill("https://gateway.example/docs/mcp");
      await dialog
        .getByLabel("Restricted MCP key · write only")
        .fill("fixture-private-key-discarded");
      await dialog
        .getByRole("button", { name: "Close Runtime credential form" })
        .click();
      expect(
        await page.evaluate(() =>
          JSON.stringify({
            local: { ...localStorage },
            session: { ...sessionStorage },
            history: history.state,
          }),
        ),
      ).not.toContain("fixture-private-key-discarded");
      await page.goBack();
      const configure = page.getByRole("button", {
        name: "Configure Run",
        exact: true,
      });
      if (await configure.isVisible()) await configure.click();
      await expect(page.locator('[name="parameter-question"]')).toHaveValue(
        "Retain this documentation question",
      );
      await expect(page.getByLabel("Tool connection")).toHaveValue("zz-docs");
      await page.screenshot({
        path: testInfo.outputPath("mcp-run-draft.png"),
        fullPage: true,
      });
      connectionChanged = true;
      await page.goto(`/runs/${failedRun.runId}`);
      await expect(
        page
          .getByLabel("Run failed in execute")
          .getByText("allocation_preparation_failed", { exact: true }),
      ).toBeVisible();
      await expect(
        page
          .getByLabel("Run failed in execute")
          .getByText("MCP preparation failed (authentication_failed)", {
            exact: true,
          }),
      ).toBeVisible();
      await page
        .getByRole("button", { name: "Configure another Run", exact: true })
        .click();
      await expect(
        page.getByText(
          "The docs connection now uses binding revision 2. Review it for this new Run.",
        ),
      ).toBeVisible();
      await expect(page.getByLabel("Tool connection")).toHaveValue("zz-docs");
      const start = page.getByRole("button", {
        name: "Start Workflow Run",
        exact: true,
      });
      await expect(start).toBeDisabled();
      await page
        .getByRole("checkbox", { name: /I reviewed the retained inputs/ })
        .check();
      await expect(start).toBeEnabled();
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      await page.screenshot({
        path: testInfo.outputPath("mcp-repeat.png"),
        fullPage: true,
      });
      expect(
        calls.some(
          (path) =>
            path === "/mcp" ||
            path.startsWith("/mcp/") ||
            path.startsWith("/docs/mcp") ||
            path.startsWith("/v1/operations/runtime-configs/"),
        ),
      ).toBe(false);
    });
  }
