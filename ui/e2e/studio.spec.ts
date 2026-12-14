import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { parse } from "yaml";
import { expect, test } from "@playwright/test";
import { audit as auditBuilder } from "../src/test/builders";
import {
  authSession,
  fulfillEmptyPageOrNotFound,
  fulfillError,
  fulfillJSON,
  mockAPI,
} from "./support/mock-api";

// Fixture copies of authored definitions (tests never read configs/).
const fixtureRoot = resolve(process.cwd(), "src/routes/studio/testdata");
for (const width of [1440, 390, 320]) {
  test(`studio advanced forms preserve authored contracts at ${width}px`, async ({
    page,
  }, testInfo) => {
    await page.setViewportSize({ width, height: 900 });
    const errors: string[] = [],
      mutations: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await mockAPI(
      page,
      async (route, request, url) => {
        if (request.method() !== "GET") mutations.push(request.method());
        const kind = url.pathname.split("/").at(-1)!;
        if (kind !== "llm-gateways") return fulfillEmptyPageOrNotFound(route);
        return fulfillJSON(route, {
          items: [
            {
              ref: {
                kind,
                name: "local-litellm",
                version: "1",
                digest: `sha256:${"a".repeat(64)}`,
              },
              source: "operator",
              body: {
                protocol: "openai-compatible@1",
                url: "http://127.0.0.1:4000",
              },
            },
          ],
          page: { hasMore: false },
        });
      },
      { session: authSession("owner", ["user"]) },
    );
    await page.goto("/catalog/studio");
    const load = async (source: string) => {
      await page
        .getByRole("button", { name: "Import YAML", exact: true })
        .click();
      await page.getByLabel("Paste YAML").fill(source);
      await page
        .getByRole("button", { name: "Load draft", exact: true })
        .click();
    };
    const select = async (title: string) => {
      if (width <= 800)
        await page.getByRole("button", { name: "Graph", exact: true }).click();
      await page
        .locator(".studio-node-select")
        .filter({ hasText: title })
        .click();
    };
    const exported = async () => {
      const promise = page.waitForEvent("download");
      await page
        .getByRole("button", { name: "Export YAML", exact: true })
        .click();
      return readFileSync((await (await promise).path())!, "utf8");
    };
    const original = readFileSync(
      resolve(fixtureRoot, "openapi_from_workspace_v7_memory.yaml"),
      "utf8",
    );
    const expected = parse(original),
      stage = expected.spec.stages.dependency_discovery;
    await load(`# Advanced form note\n${original}`);
    await select("dependency_discovery");
    await page.getByLabel("Source 1 target").fill("project");
    await page.getByLabel("Source 1 target").press("Tab");
    stage.context.workspace.sources[0].target = "project";
    await page
      .getByRole("button", { name: "Remove workspace export", exact: true })
      .click();
    await page
      .getByRole("alertdialog")
      .getByRole("button", { name: "Remove block", exact: true })
      .click();
    await page
      .getByRole("button", { name: "Add workspace export", exact: true })
      .click();
    await page.getByRole("button", { name: "Undo", exact: true }).click();
    await expect(
      page.getByRole("button", { name: "Add workspace export", exact: true }),
    ).toBeVisible();
    await page.getByRole("button", { name: "Redo", exact: true }).click();
    await expect(
      page.getByRole("combobox", { name: "State output", exact: true }),
    ).toHaveValue("workspace_state");
    await page.getByText("Stage execution overrides", { exact: true }).click();
    await page
      .getByRole("button", {
        name: "Choose stage agent analyst gateway from catalog",
        exact: true,
      })
      .click();
    await page
      .getByRole("button", { name: "Use local-litellm@1", exact: true })
      .click();
    expected.spec.executionConfig.stages.dependency_discovery.agents.analyst.llmGateway =
      "local-litellm@1";
    await select("Execution defaults");
    await page
      .getByLabel("Default workers model policy", { exact: true })
      .fill("worker@3");
    await page
      .getByLabel("Default workers model policy", { exact: true })
      .press("Tab");
    expected.spec.executionConfig.workers.modelPolicy = "worker@3";
    for (const theme of ["light", "dark", "black"]) {
      await page.evaluate((theme) => {
        document.documentElement.dataset.theme = theme;
      }, theme);
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      await page.screenshot({
        animations: "disabled",
        path: testInfo.outputPath(`studio-routing-${theme}-${width}.png`),
      });
    }
    await select("openapi_build");
    await page.getByRole("button", { name: "Add reference file" }).click();
    await page.getByLabel("Reference file 1").selectOption("dependency_report");
    await page.getByLabel("File 1 path").fill(".materials/dependencies.md");
    await page.getByLabel("File 1 path").press("Tab");
    await page
      .getByRole("button", { name: "Prepare OpenAPI document" })
      .click();
    await page.getByLabel("OpenAPI input").selectOption("existing_openapi");
    const context = expected.spec.stages.openapi_build.context;
    context.workspace.files = [
      { artifact: "dependency_report", target: ".materials/dependencies.md" },
    ];
    context.documents = [
      { artifact: "existing_openapi", toolset: "openapi@1", target: "openapi" },
    ];
    for (const theme of ["light", "dark", "black"]) {
      await page.evaluate((theme) => {
        document.documentElement.dataset.theme = theme;
      }, theme);
      await expect(page.getByLabel("OpenAPI input")).toHaveValue(
        "existing_openapi",
      );
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
    }
    const source = await exported();
    expect(source).toContain("# Advanced form note");
    expect(parse(source)).toEqual(expected);
    await load(`apiVersion: contractor/v1alpha1
kind: Workflow
metadata: {name: notes, version: "1"}
spec:
  entryStage: diagram
  inputs:
    draft: {required: true, mediaTypes: [text/markdown]}
    references: {required: false, materialSet: true, mediaTypes: [text/plain]}
    baseline: {required: false, mediaTypes: [text/vnd.likec4]}
  stages:
    diagram:
      objective: Update the model and notes
      planner: passthrough@1
      agents: {builder: {template: diagram_builder@1, namespace: builder}}
      context:
        artifacts:
          draft: {namespace: inputs, name: draft, required: true}
          references: {namespace: inputs, name: references, required: false}
          baseline: {namespace: inputs, name: baseline, required: false}
        workspace: {mode: overlay, sources: []}
      result:
        artifacts:
          revised: {required: true, mediaTypes: [text/markdown], from: {namespace: builder, name: revised}}
      on:
        succeeded: {succeed: {}}
        failed: {fail: {}}
        interrupted: {fail: {}}
`);
    await select("diagram");
    await page.getByRole("button", { name: "Add reference file" }).click();
    await page.getByLabel("Reference file 1").selectOption("draft");
    await page.getByLabel("File 1 path").fill("notes.md");
    await page.getByLabel("File 1 path").press("Tab");
    await page.getByLabel("File 1 output").selectOption("revised");
    await page.getByRole("button", { name: "Add material set" }).click();
    await page.getByLabel("Set 1 directory").fill("references");
    await page.getByLabel("Set 1 directory").press("Tab");
    await page.getByRole("button", { name: "Prepare LikeC4 document" }).click();
    await page.getByLabel("LikeC4 input").selectOption("baseline");
    for (const theme of ["light", "dark", "black"]) {
      await page.evaluate((theme) => {
        document.documentElement.dataset.theme = theme;
      }, theme);
      await expect(page.getByLabel("Material set 1")).toHaveValue("references");
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
    }
    expect(parse(await exported()).spec.stages.diagram.context).toMatchObject({
      workspace: {
        sources: [],
        files: [{ artifact: "draft", target: "notes.md", output: "revised" }],
        sets: [{ artifact: "references", target: "references" }],
      },
      documents: [
        { artifact: "baseline", toolset: "likec4@1", target: "architecture" },
      ],
    });
    const toolSource = readFileSync(
        resolve(fixtureRoot, "audit_sqlmap_scan.yaml"),
        "utf8",
      ),
      toolExpected = parse(toolSource);
    await load(toolSource);
    await select("Tool execution");
    await page.getByLabel("level literal type").selectOption("boolean");
    toolExpected.spec.execution.arguments.level.value = false;
    await page.getByLabel("risk source").selectOption("parameter");
    await page.getByLabel("risk binding name").fill("risk_level");
    await page.getByLabel("risk binding name").press("Tab");
    toolExpected.spec.execution.arguments.risk = {
      source: "parameter",
      name: "risk_level",
    };
    await page.getByRole("button", { name: "Validate", exact: true }).click();
    await expect(
      page.getByText("No errors in local checks.", { exact: true }),
    ).toBeVisible();
    const result = await exported();
    expect(result).toContain("# SQLMap's lowest supported test level and risk");
    expect(parse(result)).toEqual(toolExpected);
    expect(
      await page.evaluate(() =>
        Object.keys(localStorage).filter((key) => key !== "contractor.theme"),
      ),
    ).toEqual([]);
    expect(await page.evaluate(() => sessionStorage.length)).toBe(0);
    expect(errors).toEqual([]);
    expect(mutations).toEqual([]);
  });
}
for (const width of [1440, 390, 320]) {
  test(`studio imports, edits and exports authored YAML at ${width}px`, async ({
    page,
  }, testInfo) => {
    await page.setViewportSize({ width, height: 900 });
    const errors: string[] = [],
      mutations: string[] = [];
    let failCatalogPage = true;
    page.on("pageerror", (error) => errors.push(error.message));
    await mockAPI(
      page,
      async (route, request, url) => {
        if (request.method() !== "GET") mutations.push(request.method());
        if (url.pathname === "/v1/configurations/agent-templates") {
          expect(url.searchParams.get("limit")).toBe("50");
          const template = (version: string) => ({
            ref: {
              kind: "agent-templates",
              name: "workspace_source_graph_analyst",
              version,
              digest: `sha256:${"a".repeat(64)}`,
            },
            source: "operator",
            body: {
              description: "Source graph analyst",
              runtime: "adk@1",
              instructions: {
                ref: "instructions/source-graph-analyst.md",
                digest: `sha256:${"a".repeat(64)}`,
              },
              sandboxProfile: "local-workdir@1",
              toolsets: [],
            },
          });
          if (url.searchParams.has("cursor")) {
            expect(url.searchParams.get("q")).toBe("source graph");
            if (failCatalogPage) {
              failCatalogPage = false;
              await fulfillError(
                route,
                500,
                "internal_error",
                "Retry this catalog page",
              );
            } else
              await fulfillJSON(route, {
                items: [template("3"), template("4")],
                page: { hasMore: false },
              });
          } else
            await fulfillJSON(route, {
              items: [template("3")],
              page: { hasMore: true, nextCursor: "catalog-page-two" },
            });
          return;
        }
        if (url.pathname === "/v1/workflows") {
          await fulfillJSON(route, {
            items: [
              {
                ref: { name: "audit-openapi-operation-trace", version: "2" },
                entryStage: "check",
                inputs: {},
                outputs: {},
                parameters: {},
              },
            ],
            page: { hasMore: false },
          });
          return;
        }
        if (url.pathname === "/v1/configurations/model-policies") {
          await fulfillJSON(route, {
            items: [
              {
                ref: {
                  kind: "model-policies",
                  name: "worker",
                  version: "3",
                  digest: `sha256:${"a".repeat(64)}`,
                },
                source: "operator",
                body: { model: "test-model", contextWindowTokens: 10000 },
              },
            ],
            page: { hasMore: false },
          });
          return;
        }
        await fulfillEmptyPageOrNotFound(route);
      },
      { session: authSession("owner", ["user"]) },
    );
    await page.goto("/catalog/studio");
    await expect(
      page.getByRole("heading", { name: "Node Studio", exact: true }),
    ).toBeVisible();
    const original = readFileSync(
      resolve(fixtureRoot, "openapi_from_workspace_v7_memory.yaml"),
      "utf8",
    );
    await page
      .getByRole("button", { name: "Import YAML", exact: true })
      .click();
    await page.getByLabel("YAML file").setInputFiles({
      name: "workflow.yaml",
      mimeType: "application/yaml",
      buffer: Buffer.from(`# Keep this bundle comment\n${original}`),
    });
    await page.getByRole("button", { name: "Load draft", exact: true }).click();
    await expect(
      page.getByText("openapi-from-workspace@7", { exact: true }),
    ).toBeVisible();
    const move = page.getByRole("button", {
      name: "Move dependency_discovery",
      exact: true,
    });
    const node = move.locator("..");
    const left = await node.evaluate(
      (node) => (node as HTMLElement).style.left,
    );
    await move.press("ArrowRight");
    await expect(node).not.toHaveCSS("left", left);
    await page
      .getByRole("button", { name: "Auto arrange", exact: true })
      .click();
    await expect(node).toHaveCSS("left", left);
    expect(
      await page.locator(".studio-wires path").evaluateAll((paths) =>
        paths.every((path) => {
          const bounds = (path as SVGGraphicsElement).getBBox();
          const svg = (path as SVGElement).ownerSVGElement!;
          return (
            bounds.x >= 0 &&
            bounds.y >= 0 &&
            bounds.x + bounds.width <= svg.width.baseVal.value &&
            bounds.y + bounds.height <= svg.height.baseVal.value
          );
        }),
      ),
    ).toBe(true);
    await expect(
      page.getByRole("button", { name: "Undo", exact: true }),
    ).toBeDisabled();
    await page.getByRole("button", { name: "Fit graph", exact: true }).click();
    expect(
      await page.locator(".studio-world").evaluate((world) => {
        const bounds = world.getBoundingClientRect();
        const viewport = document.querySelector(".studio-viewport")!;
        return (
          bounds.width <= viewport.clientWidth + 1 &&
          bounds.height <= viewport.clientHeight + 1
        );
      }),
    ).toBe(true);
    await page
      .getByRole("button", { name: "Auto arrange", exact: true })
      .click();
    await page
      .locator(".studio-node-select")
      .filter({ hasText: "dependency_discovery" })
      .click();
    const planner = page.getByLabel("Planner", { exact: true });
    await planner.fill("router@1");
    await planner.press("Tab");
    await page.getByRole("button", { name: "Undo", exact: true }).click();
    await expect(planner).toHaveValue("passthrough@1");
    await page.getByRole("button", { name: "Redo", exact: true }).click();
    await expect(planner).toHaveValue("router@1");
    await page
      .getByRole("button", {
        name: "Choose template from catalog",
        exact: true,
      })
      .click();
    await expect(
      page.getByLabel("Search catalog", { exact: true }),
    ).toBeFocused();
    await page
      .getByLabel("Search catalog", { exact: true })
      .fill("source graph");
    await page.getByRole("button", { name: "Search", exact: true }).click();
    await page
      .getByRole("button", { name: "Load more versions", exact: true })
      .click();
    await expect(page.getByRole("alert")).toContainText(
      "More versions could not be loaded",
    );
    await expect(
      page.getByRole("button", {
        name: "Use workspace_source_graph_analyst@3",
        exact: true,
      }),
    ).toBeVisible();
    await page
      .getByRole("button", { name: "Retry catalog", exact: true })
      .click();
    await expect(
      page.getByRole("button", {
        name: "Use workspace_source_graph_analyst@4",
        exact: true,
      }),
    ).toBeVisible();
    for (const theme of ["light", "dark", "black"]) {
      await page.evaluate((theme) => {
        document.documentElement.dataset.theme = theme;
      }, theme);
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      await page.screenshot({
        path: testInfo.outputPath(`studio-catalog-${theme}-${width}.png`),
      });
    }
    await page
      .getByRole("button", {
        name: "Use workspace_source_graph_analyst@4",
        exact: true,
      })
      .click();
    await expect(page.getByLabel("Template", { exact: true })).toHaveValue(
      "workspace_source_graph_analyst@4",
    );
    await page.getByRole("button", { name: "Undo", exact: true }).click();
    await expect(page.getByLabel("Template", { exact: true })).toHaveValue(
      "workspace_source_graph_analyst@3",
    );
    await page.getByRole("button", { name: "Redo", exact: true }).click();
    await page.getByRole("button", { name: "Validate", exact: true }).click();
    await expect(
      page.getByText("No errors in local checks.", { exact: true }),
    ).toBeVisible();
    const downloadPromise = page.waitForEvent("download");
    await page
      .getByRole("button", { name: "Export YAML", exact: true })
      .click();
    const download = await downloadPromise;
    const exported = readFileSync((await download.path())!, "utf8");
    expect(exported).toContain("# Keep this bundle comment");
    const authored = parse(original),
      result = parse(exported);
    authored.spec.stages.dependency_discovery.planner = "router@1";
    authored.spec.stages.dependency_discovery.agents.analyst.template =
      "workspace_source_graph_analyst@4";
    expect(result).toEqual(authored);
    // Apply syntax-error feedback without losing pending text, then revert.
    await page.getByRole("button", { name: "YAML", exact: true }).click();
    await page.getByLabel("Authored YAML").fill("kind: Workflow\nspec: [");
    await page.getByRole("button", { name: "Apply YAML", exact: true }).click();
    await expect(page.getByLabel("Authored YAML")).toHaveValue(
      "kind: Workflow\nspec: [",
    );
    await page
      .getByRole("button", { name: "Revert YAML edits", exact: true })
      .click();
    // Both other document kinds use the same lossless import/export path.
    for (const file of [
      "openapi_operation_trace.yaml",
      "workspace_openapi_builder_v3_memory.yaml",
    ]) {
      const source = readFileSync(resolve(fixtureRoot, file), "utf8");
      const expected = parse(source);
      await page
        .getByRole("button", { name: "Import YAML", exact: true })
        .click();
      await page.getByLabel("Paste YAML").fill(source);
      await page
        .getByRole("button", { name: "Load draft", exact: true })
        .click();
      if (expected.kind === "AuditProfile") {
        await page
          .locator(".studio-node-select")
          .filter({ hasText: "trace" })
          .click();
        await page
          .getByRole("button", {
            name: "Choose workflow from catalog",
            exact: true,
          })
          .click();
        await page.getByRole("button", { name: "Cancel", exact: true }).click();
        await expect(page.getByLabel("Workflow", { exact: true })).toHaveValue(
          "audit-openapi-operation-trace@1",
        );
        await page
          .getByRole("button", {
            name: "Choose workflow from catalog",
            exact: true,
          })
          .click();
        await page
          .getByRole("button", {
            name: "Use audit-openapi-operation-trace@2",
            exact: true,
          })
          .click();
        expected.spec.workflows.trace.ref = "audit-openapi-operation-trace@2";
      } else {
        await page
          .locator(".studio-node-select")
          .filter({ hasText: "Instructions" })
          .click();
        await page
          .getByLabel("Instructions file", { exact: true })
          .fill("instructions/updated-builder.md");
        await page
          .getByLabel("Instructions file", { exact: true })
          .press("Tab");
        expected.spec.instructions.ref = "instructions/updated-builder.md";
      }
      await page.getByRole("button", { name: "Validate", exact: true }).click();
      await expect(
        page.getByText("No errors in local checks.", { exact: true }),
      ).toBeVisible();
      const promise = page.waitForEvent("download");
      await page
        .getByRole("button", { name: "Export YAML", exact: true })
        .click();
      expect(
        parse(readFileSync((await (await promise).path())!, "utf8")),
      ).toEqual(expected);
    }
    for (const theme of ["light", "dark", "black"]) {
      await page.evaluate((theme) => {
        document.documentElement.dataset.theme = theme;
      }, theme);
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      await page.screenshot({
        path: testInfo.outputPath(`studio-${theme}-${width}.png`),
      });
    }
    expect(
      await page.evaluate(() =>
        Object.keys(localStorage).filter((key) => key !== "contractor.theme"),
      ),
    ).toEqual([]);
    expect(await page.evaluate(() => sessionStorage.length)).toBe(0);
    expect(mutations).toEqual([]);
    expect(errors).toEqual([]);
  });
}

test("studio live links to common Tasks and keeps its local design draft", async ({
  page,
}) => {
  const audit = auditBuilder("project_studio", "audit_studio", "completed", {
    taskCount: 2,
  });
  const mutations: string[] = [];
  await mockAPI(
    page,
    async (route, request, url) => {
      if (request.method() !== "GET") mutations.push(request.method());
      if (url.pathname === "/v1/audits/audit_studio")
        return fulfillJSON(route, audit, 200, { ETag: `"${audit.revision}"` });
      return fulfillEmptyPageOrNotFound(route);
    },
    { session: authSession("owner", ["user"]) },
  );
  await page.goto("/catalog/studio?audit=audit_studio");
  await expect(
    page.getByRole("link", { name: "Open tasks and saved results" }),
  ).toHaveAttribute("href", "/projects/project_studio/audits/audit_studio");
  await expect(page.getByText("completed", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Design", exact: true }).click();
  await page.getByLabel("Objective").fill("Keep this local objective");
  await page.getByLabel("Objective").press("Tab");
  await page.getByRole("button", { name: "Live", exact: true }).click();
  await expect(
    page.getByRole("link", { name: "Open tasks and saved results" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Design", exact: true }).click();
  await expect(page.getByLabel("Objective")).toHaveValue(
    "Keep this local objective",
  );
  expect(mutations).toEqual([]);
});

for (const width of [1440, 390]) {
  for (const theme of ["light", "dark", "black"]) {
    test(`Studio publishes a confirmed Workflow at ${width}px in ${theme}`, async ({
      page,
    }, testInfo) => {
      const { workflowResource } =
        await import("../src/test/builders-execution");
      const published = workflowResource("published-copy");
      const checks: unknown[] = [];
      const requests: Array<{ body: unknown; key: string | undefined }> = [];
      await mockAPI(
        page,
        async (route, request, url) => {
          if (
            request.method() === "POST" &&
            url.pathname === "/v1/workflows/validate"
          ) {
            checks.push(request.postDataJSON());
            return fulfillJSON(route, { valid: true });
          }
          if (request.method() === "POST" && url.pathname === "/v1/workflows") {
            requests.push({
              body: request.postDataJSON(),
              key: request.headers()["idempotency-key"],
            });
            return fulfillJSON(route, published, 201);
          }
          return fulfillEmptyPageOrNotFound(route);
        },
        { session: authSession("owner", ["user", "operations"]) },
      );
      await page.setViewportSize({ width, height: 1000 });
      await page.goto("/catalog/studio");
      await page.evaluate(
        (theme) => (document.documentElement.dataset.theme = theme),
        theme,
      );
      const source = readFileSync(
        resolve(fixtureRoot, "openapi_from_workspace_v7_memory.yaml"),
        "utf8",
      );
      await page
        .getByRole("button", { name: "Import YAML", exact: true })
        .click();
      await page.getByLabel("Paste YAML").fill(source);
      await page
        .getByRole("button", { name: "Load draft", exact: true })
        .click();
      const validate = page.getByRole("button", {
        name: "Validate",
        exact: true,
      });
      await validate.focus();
      await validate.press("Enter");
      await expect(page.getByText(/Server check passed/)).toBeVisible();
      expect(checks).toEqual([{ manifestYaml: source }]);
      expect(requests).toHaveLength(0);
      await page.getByRole("button", { name: "Publish", exact: true }).click();
      await expect(
        page.getByRole("link", { name: "Open published version" }),
      ).toBeVisible();
      expect(requests).toHaveLength(1);
      expect(requests[0]?.body).toEqual({ manifestYaml: source });
      expect(requests[0]?.key).toMatch(/^publish-workflow-ui-/);
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      await page.screenshot({
        path: testInfo.outputPath(`publication-${width}-${theme}.png`),
        fullPage: true,
      });
    });
  }
}

for (const width of [390, 1024, 1280]) {
  test(
    "Studio shows an entry node and retains the graph on return at " + width,
    async ({ page }, info) => {
      await page.setViewportSize({ width, height: width === 390 ? 844 : 720 });
      await mockAPI(page, async (route) => fulfillEmptyPageOrNotFound(route));
      await page.addInitScript(() =>
        localStorage.setItem("contractor.theme", "dark"),
      );
      await page.goto("/catalog/studio");
      const viewport = page.locator(".studio-viewport");
      const node = page.locator('.studio-node[data-selected="true"]');
      await expect(viewport).toBeVisible();
      await expect(node).toBeInViewport({ ratio: 0.9 });
      await expect
        .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
        .toBeLessThanOrEqual(width);
      const before = (await viewport.boundingBox())!.height;
      await page.locator(".studio-edge-list summary").click();
      expect((await viewport.boundingBox())!.height).toBeGreaterThanOrEqual(
        before,
      );
      await page.locator(".studio-edge-list summary").click();
      await page.getByRole("button", { name: "Zoom in" }).click();
      await page.getByRole("button", { name: "Live", exact: true }).click();
      await expect(page.getByLabel("Find a check")).toBeVisible();
      await page.getByRole("button", { name: "Design", exact: true }).click();
      await expect(page.getByLabel("Canvas zoom")).toHaveText("120%");
      await expect(node).toBeInViewport({ ratio: 0.99 });
      await page.screenshot({
        path: info.outputPath("studio-" + width + ".png"),
      });
      const rect = (await viewport.boundingBox())!;
      const position = await viewport.evaluate((el) => [
        el.scrollLeft,
        el.scrollTop,
      ]);
      await page.getByRole("button", { name: "Expand graph" }).click();
      const larger = (await viewport.boundingBox())!;
      expect(larger.height).toBeGreaterThan(rect.height + 100);
      if (width > 820) expect(larger.width).toBeGreaterThan(rect.width + 350);
      await expect(node).toBeInViewport({ ratio: 0.9 });
      await page.screenshot({
        path: info.outputPath("expanded-" + width + ".png"),
      });
      await page.keyboard.press("Escape");
      await expect(
        page.getByRole("button", { name: "Expand graph" }),
      ).toBeVisible();
      await expect(page.getByLabel("Canvas zoom")).toHaveText("120%");
      await expect
        .poll(() => viewport.evaluate((el) => [el.scrollLeft, el.scrollTop]))
        .toEqual(position);
    },
  );
}
