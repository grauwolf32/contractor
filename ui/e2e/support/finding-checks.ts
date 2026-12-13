import {
  expect,
  type APIRequestContext,
  type Locator,
  type Page,
} from "@playwright/test";
import { readFile } from "node:fs/promises";
import type { components } from "../../src/api/generated/public";
import { artifactDetailPath } from "../../src/app/artifact-path";

type S = components["schemas"];

// A saved code document and its evidence record are both JSON. Their order
// depends on the saved references. Only the record renders retained files.
async function openRetainedFiles(page: Page, row: Locator) {
  const conclusion = row.getByRole("region", {
    name: "Accepted check conclusion",
    exact: true,
  });
  const disclosures = conclusion.getByText("Read evidence and captures", {
    exact: true,
  });
  await expect(disclosures.first()).toBeVisible();
  for (const disclosure of await disclosures.all()) await disclosure.click();
  const record = conclusion.locator("details").filter({
    has: page.getByRole("heading", { name: "Accepted evidence", exact: true }),
  });
  await expect(record).toHaveCount(1);
  const files = record.locator(".issues-evidence-file").filter({
    has: page.getByText(/^Retained capture or source [0-9]+$/),
  });
  await expect(files).toHaveCount(2);
  return files;
}

/** Called by the existing mandatory stack journey; every write uses public APIs. */
export async function exerciseFindingChecks(
  page: Page,
  request: APIRequestContext,
  apiURL: string,
  controlURL: string,
  token: string,
  projectId: string,
  findingId: string,
  read: <T>(path: string) => Promise<T>,
) {
  const control = (action: string) =>
    request.post(`${controlURL}/${action}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
  const target = await control("finding-target");
  expect(target.status()).toBe(200);
  const before = await read<S["ProjectFinding"]>(
    `/v1/projects/${projectId}/findings/${findingId}`,
  );
  const project = await read<S["Project"]>(`/v1/projects/${projectId}`);
  const write = async (
    method: string,
    path: string,
    body?: unknown,
    revision?: string,
  ) => {
    const response = await page.evaluate(
      async ({ apiURL, path, method, body, revision }) => {
        const session = await (
          await fetch(apiURL + "/v1/auth/session", { credentials: "include" })
        ).json();
        const response = await fetch(apiURL + path, {
          method,
          credentials: "include",
          headers: {
            "X-CSRF-Token": session.csrfToken,
            ...(body ? { "Content-Type": "application/json" } : {}),
            ...(revision ? { "If-Match": `"${revision}"` } : {}),
          },
          ...(body ? { body: JSON.stringify(body) } : {}),
        });
        return response.status;
      },
      { apiURL, method, path, body, revision },
    );
    expect([200, 201, 202, 204]).toContain(response);
  };
  await write(
    "PATCH",
    `/v1/projects/${projectId}`,
    { httpTarget: await target.json() },
    project.revision,
  );
  await page.goto(`/issues/${projectId}/${findingId}?tab=history`);
  const history = page.getByRole("region", { name: "Independent sources" });
  await history
    .getByRole("button", { name: "Validate on target", exact: true })
    .click();
  await page
    .getByRole("dialog")
    .getByLabel("Assertion to check")
    .fill(
      "The mapped deployment exposes a private key via GET /finding-target/probe",
    );
  const launch = async (label: string) => {
    const response = page.waitForResponse(
      (response) =>
        response.request().method() === "POST" &&
        response.url().endsWith(`/v1/projects/${projectId}/runs`),
    );
    await page
      .getByRole("dialog")
      .getByRole("button", { name: label, exact: true })
      .click();
    const admitted = await response;
    expect(admitted.status()).toBe(202);
    const { runId } = (await admitted.json()) as S["CreateRunResponse"];
    await expect
      .poll(
        async () => {
          const run = await read<S["RunStatus"]>(`/v1/runs/${runId}`);
          return run.state === "succeeded" && run.deletable;
        },
        { timeout: 180_000 },
      )
      .toBe(true);
    return runId;
  };
  const accepted = async (runId: string) => {
    let cursor: string | undefined;
    do {
      const records = await read<S["ProjectFindingSourceHistoryPage"]>(
        `/v1/projects/${projectId}/finding-sources/${before.firstReceiptId}/history?limit=64${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ""}`,
      );
      for (const record of records.items) {
        const ref = record.artifact;
        const doc = await read<{ kind: string; runId: string }>(
          `/v1/projects/${projectId}/artifacts/${ref.namespace}/${ref.name}?revision=${ref.revision}`,
        );
        if (doc.kind === "judgment" && doc.runId === runId) return ref;
      }
      cursor = records.page.hasMore ? records.page.nextCursor : undefined;
    } while (cursor);
    throw new Error("No accepted check acknowledgement in retained history");
  };
  const openResult = async (ref: S["ExactArtifactRef"]) => {
    await history
      .getByRole("button", { name: "Refresh history", exact: true })
      .click();
    const row = history.locator(".issues-check-record").filter({
      has: page.locator(
        `:scope > a[href="${artifactDetailPath({ kind: "project", id: projectId }, ref)}"]`,
      ),
    });
    try {
      if ((await row.getAttribute("open")) === null)
        await row.locator(":scope > summary").click();
    } catch (error) {
      const records = await history
        .locator(".issues-check-record a")
        .evaluateAll((links) =>
          links.slice(0, 64).map((link) => link.getAttribute("href")),
        );
      const alerts = await history.getByRole("alert").allTextContents();
      throw new Error(
        `Exact history row unavailable: ${JSON.stringify({ ref, records, alerts })}`,
        { cause: error },
      );
    }
    await expect(
      row.getByRole("heading", {
        name: "Accepted check conclusion",
        exact: true,
      }),
    ).toBeVisible();
    return row;
  };
  const validation = await launch("Start validation");
  const baseline = await accepted(validation);
  const result = await openResult(baseline);
  await expect(
    result.getByText("Reproduced under tested conditions", { exact: true }),
  ).toBeVisible();
  const captures = (await openRetainedFiles(page, result)).filter({
    has: page.getByRole("link", { name: "Open HTTP exchange", exact: true }),
  });
  await expect(captures).toHaveCount(2);
  for (const capture of await captures.all())
    await capture.getByRole("button", { name: "Preview", exact: true }).click();
  await expect(result).toContainText("/finding-target/control");
  await expect(result).toContainText("/finding-target/probe");
  await write("DELETE", `/v1/runs/${validation}`);
  expect((await control("fix-finding-target")).status()).toBe(204);
  await result
    .getByRole("button", { name: "Retest this result", exact: true })
    .click();
  await expect(page.getByRole("dialog")).toContainText("before fix");
  const retest = await launch("Start retest");
  const repeated = await openResult(await accepted(retest));
  await expect(
    repeated.getByText("Not reproduced under tested conditions", {
      exact: true,
    }),
  ).toBeVisible();
  await repeated
    .getByText("Compare with selected baseline", { exact: true })
    .click();
  await expect(
    repeated.getByRole("region", { name: "Baseline", exact: true }),
  ).toContainText("before fix");
  await expect(
    repeated.getByRole("region", { name: "Retest", exact: true }),
  ).toContainText("after fix");

  // Continue the same mandatory real-stack journey with exact source archives.
  const uploadSource = async (name: string, file: string | undefined) => {
    if (!file)
      throw new Error("The UI stack must supply both Finding source archives");
    const data = Array.from(await readFile(file));
    const response = await page.evaluate(
      async ({ apiURL, projectId, name, data }) => {
        const session = await (
          await fetch(apiURL + "/v1/auth/session", { credentials: "include" })
        ).json();
        const response = await fetch(
          `${apiURL}/v1/projects/${projectId}/artifacts/sources/${name}`,
          {
            method: "PUT",
            credentials: "include",
            headers: {
              "X-CSRF-Token": session.csrfToken,
              "If-None-Match": "*",
              "Content-Type": "application/zip",
            },
            body: new Uint8Array(data),
          },
        );
        return {
          status: response.status,
          body: (await response.json()) as S["ArtifactWriteResponse"],
        };
      },
      { apiURL, projectId, name, data },
    );
    expect(response.status).toBe(201);
    return response.body.artifact;
  };
  const originalSource = await uploadSource(
    "finding-before",
    process.env.CONTRACTOR_UI_E2E_FINDING_SOURCE_BEFORE,
  );
  // The source ZIP must stay selectable after this binding changes media type.
  await write(
    "PUT",
    `/v1/projects/${projectId}/artifacts/sources/${originalSource.name}`,
    { note: "The source archive is retained in the previous version." },
    originalSource.revision,
  );
  const latestSource = await read<S["ArtifactMetadata"]>(
    `/v1/projects/${projectId}/artifacts/sources/${originalSource.name}/metadata`,
  );
  expect(latestSource.mediaType).toBe("application/json");
  const fixedSource = await uploadSource(
    "finding-after",
    process.env.CONTRACTOR_UI_E2E_FINDING_SOURCE_AFTER,
  );
  const currentProject = await read<S["Project"]>(`/v1/projects/${projectId}`);
  await write(
    "PATCH",
    `/v1/projects/${projectId}`,
    { httpTarget: null },
    currentProject.revision,
  );
  const selectSource = async (ref: S["ExactArtifactRef"], current = ref) => {
    await page
      .getByRole("dialog")
      .getByRole("button", { name: "Choose source version", exact: true })
      .click();
    let picker = page.getByRole("dialog", {
      name: "Choose source material",
      exact: true,
    });
    await picker
      .getByRole("searchbox", { name: "Search loaded materials", exact: true })
      .fill(ref.name);
    const label = `${ref.namespace}/${ref.name}@${ref.revision}`;
    await picker
      .getByRole("button", {
        name: `${current.namespace}/${current.name}@${current.revision}`,
        exact: true,
      })
      .click();
    await picker
      .getByRole("button", { name: "Choose material", exact: true })
      .click();
    picker = page.getByRole("dialog", {
      name: "Choose exact source version",
      exact: true,
    });
    await picker.getByRole("button", { name: label, exact: true }).click();
    await picker
      .getByRole("button", { name: "Use exact source version", exact: true })
      .click();
  };
  await history
    .getByRole("button", { name: "Validate in sources", exact: true })
    .click();
  await page
    .getByRole("dialog")
    .getByLabel("Assertion to check")
    .fill("The selected code's probe returns a hard-coded private key");
  await selectSource(originalSource, latestSource.artifact);
  const sourceValidation = await launch("Start validation");
  const sourceResult = await openResult(await accepted(sourceValidation));
  await expect(
    sourceResult.getByText("Claim supported in inspected sources", {
      exact: true,
    }),
  ).toBeVisible();
  // Check all three direct materials separately from the two retained copies.
  const sourceFiles = sourceResult.locator(".issues-evidence-file").filter({
    has: page.getByText(/^Check evidence [0-9]+$/),
  });
  await expect(sourceFiles).toHaveCount(3);
  const retained = await openRetainedFiles(page, sourceResult);
  for (const file of [...(await sourceFiles.all()), ...(await retained.all())])
    await file.getByRole("button", { name: "Preview", exact: true }).click();
  const proof = retained.getByRole("region", {
    name: "Code evidence",
    exact: true,
  });
  await expect(proof).toBeVisible();
  await expect(proof).toContainText("fixture-only-key");
  await write("DELETE", `/v1/runs/${sourceValidation}`);
  await sourceResult
    .getByRole("button", { name: "Retest this result", exact: true })
    .click();
  await expect(page.getByRole("dialog")).toContainText(originalSource.revision);
  await selectSource(fixedSource);
  const sourceRetest = await launch("Start retest");
  const sourceRepeated = await openResult(await accepted(sourceRetest));
  await expect(
    sourceRepeated.getByText("Refuted under inspected source conditions", {
      exact: true,
    }),
  ).toBeVisible();
  await sourceRepeated
    .getByText("Compare with selected baseline", { exact: true })
    .click();
  await expect(
    sourceRepeated.getByRole("region", { name: "Baseline", exact: true }),
  ).toContainText("before fix");
  await expect(
    sourceRepeated.getByRole("region", { name: "Retest", exact: true }),
  ).toContainText("after fix");
  await expect(sourceRepeated).toContainText(
    "does not identify the live deployment",
  );
  await expect(
    (await openResult(baseline)).getByText(
      "Reproduced under tested conditions",
      { exact: true },
    ),
  ).toBeVisible();
  const after = await read<S["ProjectFinding"]>(
    `/v1/projects/${projectId}/findings/${findingId}`,
  );
  expect([
    after.state,
    after.analystVerdict,
    after.analystSeverity,
    after.rationale,
  ]).toEqual([
    before.state,
    before.analystVerdict,
    before.analystSeverity,
    before.rationale,
  ]);
}
