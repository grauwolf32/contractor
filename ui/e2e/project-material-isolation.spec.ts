import { readFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";
import type { components } from "../src/api/generated/public";

type Schema = components["schemas"];
type Ref = Schema["ExactArtifactRef"];

test.skip(
  process.env.CONTRACTOR_UI_STACK !== "1",
  "Requires the real Server and browser stack",
);

// Use the same signed-in browser for fixture setup and UI checks. Never
// synthesize responses, retained links, publication statuses or consent.
function projectAPI(page: Page) {
  const origin = process.env.CONTRACTOR_UI_E2E_API_URL!;
  return async (
    path: string,
    options: {
      method?: string;
      body?: unknown;
      key?: string;
      type?: string;
      match?: string;
      status?: number;
    } = {},
  ) => {
    const response = await page.evaluate(
      async ({ origin, path, options }) => {
        const headers: Record<string, string> = {};
        if (options.method) {
          const session = await (
            await fetch(origin + "/v1/auth/session", { credentials: "include" })
          ).json();
          headers["X-CSRF-Token"] = session.csrfToken;
        }
        if (options.body !== undefined)
          headers["Content-Type"] = options.type ?? "application/json";
        if (options.key) headers["Idempotency-Key"] = options.key;
        if (options.match === "*") headers["If-None-Match"] = "*";
        else if (options.match)
          headers["If-Match"] = JSON.stringify(options.match);
        const response = await fetch(origin + path, {
          credentials: "include",
          method: options.method ?? "GET",
          headers,
          ...(options.body === undefined
            ? {}
            : {
                body: options.type
                  ? String(options.body)
                  : JSON.stringify(options.body),
              }),
        });
        return { status: response.status, text: await response.text() };
      },
      { origin, path, options },
    );
    expect(response.status, path + " " + response.text.slice(0, 200)).toBe(
      options.status ?? 200,
    );
    return response.text;
  };
}

test("Project materials keep marked secondary results and exclude technical files after producer deletion", async ({
  page,
}) => {
  await page.goto("/catalog/workflows");
  await page
    .getByLabel("Username")
    .fill(process.env.CONTRACTOR_UI_E2E_USERNAME!);
  await page
    .getByLabel("Password")
    .fill(process.env.CONTRACTOR_UI_E2E_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(
    page.getByRole("navigation", { name: "Primary navigation" }),
  ).toBeVisible();

  const raw = projectAPI(page);
  const api = async <T>(
    path: string,
    options?: Parameters<typeof raw>[1],
  ): Promise<T> => JSON.parse(await raw(path, options)) as T;
  const { projectId } = await api<Schema["Project"]>("/v1/projects", {
    method: "POST",
    key: "materials",
    body: {
      kind: "project",
      name: "Document review",
      description: "Independent edits",
    },
    status: 201,
  });
  const project = "/projects/" + projectId;
  const root = "/v1" + project;
  const upload = async (name: string, body: string, type = "text/markdown") =>
    (
      await api<Schema["ArtifactWriteResponse"]>(
        root + "/artifacts/docs/" + name,
        { method: "PUT", match: "*", body, type, status: 201 },
      )
    ).artifact;
  // Require real local horizontal scroll in *both* rendered blocks, even at
  // desktop width. Neither should force scrolling on the surrounding page.
  const tableRow = (cell: string) => "|" + (cell + "|").repeat(96);
  const appendix = [
    "",
    "```text",
    "wide-sample".repeat(40),
    "```",
    "",
    tableRow("Sample"),
    tableRow("---"),
    tableRow("Entry"),
    "",
  ].join("\n");
  const inputs = {
    base: await upload("base", "alpha\nmiddle\nomega\n" + appendix),
    left: await upload("left", "one\nmiddle\nomega\n" + appendix),
    right: await upload("right", "alpha\nmiddle\ntwo\n" + appendix),
  };
  const submit = () =>
    api<{ runId: string }>(root + "/runs", {
      method: "POST",
      key: "merge",
      body: { workflow: "document-merge@3", artifacts: inputs },
      status: 202,
    });
  const { runId } = await submit();
  const run = "/v1/runs/" + runId;
  await expect
    .poll(async () => (await api<Schema["RunStatus"]>(run)).state)
    .toBe("succeeded");
  expect((await submit()).runId).toBe(runId);
  await raw(root + "/runs", {
    method: "POST",
    key: "merge",
    body: {
      workflow: "document-merge@3",
      artifacts: { ...inputs, right: inputs.base },
    },
    status: 409,
  });
  const status = await api<Schema["RunStatus"]>(run);
  expect(status.outputPublications.map((p) => p.output).sort()).toEqual([
    "merge_patch",
    "merged_document",
  ]);
  const target = (name: string) =>
    status.outputPublications.find((p) => p.output === name)!.target!;
  const patch = target("merge_patch");
  const documentRef = target("merged_document");
  const report = await raw(run + "/outputs/merge_report");
  const chosen = await upload("chosen", report, "application/json");
  const expectedPatch = await raw(run + "/outputs/merge_patch");
  expect(expectedPatch).toContain("+two");
  const readExact = (ref: Ref) =>
    raw(
      root +
        "/artifacts/" +
        ref.namespace +
        "/" +
        ref.name +
        "?revision=" +
        ref.revision,
    );
  expect(await readExact(documentRef)).toBe("one\nmiddle\ntwo\n" + appendix);

  const audit = await api<Schema["Audit"]>(root + "/audits", {
    method: "POST",
    key: "review",
    body: { profile: { name: "document-review", version: "1" }, inputs },
    status: 201,
  });
  const check = "/v1/audits/" + audit.auditId;
  await api(check + "/start", {
    method: "POST",
    key: "start",
    match: String(audit.revision),
  });
  await expect
    .poll(async () => (await api<Schema["Audit"]>(check)).state, {
      timeout: 60_000,
    })
    .toBe("completed");
  const tasks = await api<Schema["AuditTaskPage"]>(check + "/tasks");
  const history = () =>
    api<Schema["AuditTaskAttemptPage"]>(
      check + "/tasks/" + tasks.items[0]!.document.task_id + "/attempts",
    );
  const child = (await history()).items[0]!.run_id!;
  const remove = async (id: string) => {
    const path = "/v1/runs/" + id;
    await expect
      .poll(async () => (await api<Schema["RunStatus"]>(path)).deletable)
      .toBe(true);
    await raw(path, { method: "DELETE", status: 204 });
  };
  await remove(child);
  expect((await history()).items[0]!.run_deleted).toBe(true);
  const retained = await api<Schema["AuditMaterialPage"]>(check + "/materials");
  expect(retained.items.filter((item) => item.can_publish)).toHaveLength(2);
  const retainedPatch = retained.items.find(
    (item) => item.can_publish && item.material.media_type === "text/x-diff",
  )!;
  const technical = retained.items.find(
    (item) =>
      item.material.media_type === "application/json" && !item.can_publish,
  )!;
  expect(technical).toBeDefined();
  const auditPage = project + "/audits/" + audit.auditId + "/materials";
  const card = (name: string) =>
    page
      .locator("article.research-material")
      .filter({ has: page.getByRole("heading", { name, exact: true }) });
  const publish = card(retainedPatch.material.ref.name).getByRole("button", {
    name: "Publish to Project",
  });
  const detail = "Output settings and project publication";
  for (const theme of ["light", "dark", "black"]) {
    await page.evaluate(
      (t) => localStorage.setItem("contractor.theme", t),
      theme,
    );
    for (const width of [1440, 390]) {
      await test.step(theme + " at " + width + "px", async () => {
        await page.setViewportSize({ width, height: 1000 });
        const checkWidth = async (view: string) => {
          const actual = await page.evaluate(
            () => document.documentElement.scrollWidth,
          );
          expect
            .soft(actual, view + " in " + theme + " at " + width + "px")
            .toBe(width);
        };
        await page.goto("/runs/" + runId);
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        const publications = page.getByRole("region", {
          name: "Reusable output status",
        });
        await expect(
          publications.getByRole("link", {
            name: "target outputs/merge_patch@" + patch.revision,
          }),
        ).toBeVisible();
        await expect(publications).not.toContainText("merge_report");
        const summary = page.getByText(detail, { exact: true });
        await summary.click();
        const details = summary.locator("xpath=ancestor::details");
        await expect(details).toContainText(
          "Run only · No publication recorded",
        );
        await expect(details).toContainText("merge_report");
        await expect(
          page
            .locator(".run-result-card")
            .filter({ hasText: "merge_patch" })
            .first(),
        ).toContainText("Eligible for project");
        await checkWidth("Run details");
        const merged = page.getByRole("article", {
          name: "merged_document",
          exact: true,
        });
        await merged
          .getByRole("button", { name: "Preview", exact: true })
          .click();
        const reader = merged.locator(".markdown-artifact-preview");
        for (const selector of ["pre", "table"]) {
          const block = reader.locator(selector);
          await expect(block).toBeVisible();
          expect(
            await block.evaluate((element) => {
              element.scrollLeft = 40;
              return (
                element.scrollLeft > 0 &&
                getComputedStyle(element).overflowX === "auto"
              );
            }),
            selector + " should scroll independently",
          ).toBe(true);
        }
        await checkWidth("Run preview");
        await page.goto(project + "/artifacts");
        for (const name of [
          "docs/chosen",
          "outputs/merged_document",
          "outputs/merge_patch",
        ]) {
          await expect(
            page.getByRole("link", { name, exact: true }),
          ).toBeVisible();
        }
        await expect(
          page.getByRole("link", { name: "outputs/merge_report" }),
        ).toHaveCount(0);
        await checkWidth("Project materials");
        await page.goto(auditPage);
        await expect(publish).toBeVisible();
        const privateCard = card(technical.material.ref.name);
        await expect(privateCard).toBeVisible();
        await expect(
          privateCard.getByRole("button", { name: "Publish to Project" }),
        ).toHaveCount(0);
        await privateCard.getByRole("button", { name: /details/ }).click();
        await expect(privateCard).toContainText(technical.material.digest);
        await checkWidth("Audit details");
      });
    }
  }
  await publish.click();
  const dialog = page.getByRole("dialog", {
    name: "Publish exact material to Project",
  });
  // A stale create against an existing binding is definitive. The browser
  // must let the reviewer correct the destination without losing the source.
  await dialog.getByLabel("Collection").fill("docs");
  await dialog.getByLabel("Material name").fill("chosen");
  const conflict = page.waitForResponse(
    (r) =>
      r.request().method() === "POST" &&
      r.url().endsWith("/audit-material-publications"),
  );
  await dialog.getByRole("button", { name: "Publish exact revision" }).click();
  expect((await conflict).status()).toBe(409);
  await expect(dialog.getByRole("alert")).toBeVisible();
  expect(await readExact(chosen)).toBe(report);
  await dialog.getByLabel("Collection").fill("materials");
  await dialog.getByLabel("Material name").fill("review");
  await dialog.getByRole("button", { name: "Publish exact revision" }).click();
  await expect(dialog.getByText("Material published.")).toBeVisible();
  await remove(runId);
  expect(await readExact(patch)).toBe(expectedPatch);
  expect(await readExact(chosen)).toBe(report);
  const inventory: Ref[] = [];
  let cursor: string | undefined;
  let pageCount = 0;
  do {
    expect(++pageCount).toBeLessThanOrEqual(4);
    const params = new URLSearchParams({ limit: "2" });
    if (cursor) params.set("cursor", cursor);
    const list = await api<Schema["ArtifactPage"]>(
      root + "/artifacts?" + params.toString(),
    );
    inventory.push(...list.items.map((item) => item.artifact));
    cursor = list.page.nextCursor ?? undefined;
    expect(Boolean(cursor)).toBe(list.page.hasMore);
    expect(inventory.length).toBeLessThanOrEqual(7);
  } while (cursor);
  expect(pageCount).toBe(4);
  expect(inventory).toHaveLength(7);
  expect(inventory).toEqual(
    expect.arrayContaining([
      ...Object.values(inputs),
      chosen,
      patch,
      documentRef,
    ]),
  );
  const review = inventory.find(
    (item) => item.namespace === "materials" && item.name === "review",
  )!;
  expect(await readExact(review)).toBe(expectedPatch);
  // Overview intentionally samples only the first five current bindings.
  await page.goto(project);
  await expect(
    page.getByRole("link", { name: "5+ materials", exact: true }),
  ).toBeVisible();
  await page.goto(project + "/workflows?workflowQ=document-merge");
  await expect(page.getByText("No matching Workflows.")).toBeVisible();
  await page.goto(project + "/workflows?workflowQ=artifact-archive");
  await page
    .getByRole("button", { name: "Configure artifact-archive@2" })
    .click();
  const chooser = page.locator('select[name="artifact-source"]');
  await expect(chooser).toContainText("docs/chosen@" + chosen.revision);
  await expect(chooser).toContainText("outputs/merge_patch@" + patch.revision);
  await expect(chooser).not.toContainText("merge_report");
  await page.goto(
    project + "/artifacts/outputs/merge_patch?revision=" + patch.revision,
  );
  const downloading = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download this revision" }).click();
  expect(await readFile(await (await downloading).path(), "utf8")).toBe(
    expectedPatch,
  );
});
