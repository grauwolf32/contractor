import operationCase from "../../../../api/testdata/operation-history.json";
import { act, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import type { CreateRunRequest } from "../../api/workflows";
import { queryKeys } from "../../api/query-keys";
import {
  artifactMetadata,
  DIGEST,
  finding,
  findingSource,
  findingSourcePreview,
  project,
} from "../../test/builders";
import { runStatus } from "../../test/builders-execution";
import { fakeServer, type FakeCall, type Routes } from "../../test/fake-server";
import {
  findingCheckPolicy,
  findingCheckWorkflow,
} from "../../test/finding-check-fixtures";
import { renderWithAPI, testSession } from "../../test/render";
import { bytes, conflict, failure, json, page } from "../../test/responses";
import { IssueDetail } from "./issue-detail";

const current = finding(
  "project_check",
  "finding_check",
  {},
  { title: "Private key exposed" },
);
const archive = artifactMetadata("sources", "archive", {
  mediaType: "application/zip",
  artifact: {
    namespace: "sources",
    name: "archive",
    revision: "archive-latest",
  },
});
const selectedArchive = {
  ...archive,
  current: false,
  artifact: { ...archive.artifact, revision: "archive-selected" },
};
const currentMaterial = {
  ...archive,
  mediaType: "text/plain",
  artifact: { ...archive.artifact, revision: "text-latest" },
};

function sourceRoutes(): Routes {
  return {
    "GET /v1/projects/{projectId}": () =>
      json(project(current.projectId), 200, { ETag: '"1"' }),
    "GET /v1/workflows/{name}/versions/{version}": ({ params }) =>
      json(
        findingCheckWorkflow(
          params.name?.includes("retest") ?? false,
          "source",
        ),
      ),
    "GET /v1/projects/{projectId}/artifacts": ({ url }) =>
      json(
        url.searchParams.has("cursor")
          ? page([currentMaterial])
          : page([], "next-materials"),
      ),
    "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}/versions": ({
      url,
    }) =>
      json(
        url.searchParams.has("cursor")
          ? page([selectedArchive])
          : page([currentMaterial], "next-version"),
      ),
    "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}/archive": () =>
      failure(404),
  };
}

async function chooseSourceVersion(view: ReturnType<typeof setup>) {
  await view.user.click(
    screen.getByRole("button", { name: "Choose source version" }),
  );
  let chooser = within(
    screen.getByRole("dialog", { name: "Choose source material" }),
  );
  await view.user.click(
    await chooser.findByRole("button", {
      name: "sources/archive@text-latest",
    }),
  );
  await view.user.click(
    chooser.getByRole("button", { name: "Choose material" }),
  );
  chooser = within(
    screen.getByRole("dialog", { name: "Choose exact source version" }),
  );
  const next = await chooser.findByRole("button", { name: "Next" });
  expect(
    chooser.queryByRole("button", { name: "sources/archive@text-latest" }),
  ).not.toBeInTheDocument();
  await view.user.click(next);
  await view.user.click(
    await chooser.findByRole("button", {
      name: "sources/archive@archive-selected",
    }),
  );
  await view.user.click(
    chooser.getByRole("button", {
      name: "Use exact source version",
    }),
  );
}

function setup(
  create: (call: FakeCall) => Response | Promise<Response>,
  overrides: Routes = {},
) {
  const source = findingSource(current);
  const target = project(current.projectId, {
    httpTarget: { url: "https://target.test/" },
  });
  let revision = current.revision;
  let run = runStatus("run_check", {
    projectId: current.projectId,
    state: "running",
    deletable: false,
  });
  const server = fakeServer({
    "GET /v1/projects/{projectId}": () => json(target, 200, { ETag: '"1"' }),
    "GET /v1/projects/{projectId}/findings/{findingId}": () =>
      json({ ...current, revision }, 200, { ETag: `"${revision}"` }),
    "GET /v1/projects/{projectId}/finding-sources": () =>
      json({ ...page([findingSourcePreview(source)]), projectRevision: 1 }),
    "GET /v1/projects/{projectId}/finding-sources/{receiptId}": () =>
      json(source),
    "GET /v1/projects/{projectId}/finding-sources/{receiptId}/history": () =>
      json({ ...page([]), projectRevision: 1 }),
    "GET /v1/workflows/{name}/versions/{version}": () =>
      json(findingCheckWorkflow()),
    "GET /v1/configurations/{kind}/{name}/versions/{version}": () =>
      json(findingCheckPolicy),
    "POST /v1/projects/{projectId}/runs": create,
    "GET /v1/runs/{runId}": () => json(run),
    "POST /v1/runs/{runId}/cancel": () => {
      run = { ...run, state: "cancelling" };
      return json({ runId: run.runId, state: run.state }, 202);
    },
    ...overrides,
  });
  const view = renderWithAPI(
    <IssueDetail
      projectId={current.projectId}
      findingId={current.findingId}
      projects={[target]}
    />,
    {
      server,
      session: testSession(),
      path: `/issues/${current.projectId}/${current.findingId}?tab=history`,
    },
  );
  const admitted = () =>
    json(
      {
        runId: run.runId,
        projectId: current.projectId,
        state: "pending",
        runtimeLabels: [],
        labels: {},
        runtimeConfiguration: run.runtimeConfiguration,
      },
      202,
    );
  return {
    ...view,
    admitted,
    revision: () => {
      revision++;
    },
    settle: () => {
      run = { ...run, state: "cancelled", deletable: true };
    },
  };
}

async function launchDialog(view: ReturnType<typeof setup>) {
  await view.user.click(
    await screen.findByRole("button", { name: "Validate on target" }),
  );
  const dialog = within(screen.getByRole("dialog"));
  await waitFor(() =>
    expect(
      dialog.getByRole("button", { name: "Start validation" }),
    ).toBeEnabled(),
  );
  return dialog;
}

it.each(["http", "source"] as const)(
  "keeps the identical %s launch after a lost reply and dialog closing",
  async (method) => {
    const sent: { key: string | null; body: unknown }[] = [];
    const view = setup(
      async ({ request }) => {
        sent.push({
          key: request.headers.get("Idempotency-Key"),
          body: await request.json(),
        });
        if (sent.length === 1) throw new TypeError("Lost committed reply");
        return view.admitted();
      },
      method === "source" ? sourceRoutes() : {},
    );
    let dialog: ReturnType<typeof within>;
    if (method === "source") {
      await view.user.click(
        await screen.findByRole("button", {
          name: "Validate in sources",
        }),
      );
      dialog = within(
        screen.getByRole("dialog", { name: "Validate in sources" }),
      );
      expect(
        dialog.getByRole("button", { name: "Start validation" }),
      ).toBeDisabled();
      await chooseSourceVersion(view);
      expect(
        dialog.queryByText("No target configured"),
      ).not.toBeInTheDocument();
    } else dialog = await launchDialog(view);
    await waitFor(() =>
      expect(
        dialog.getByRole("button", { name: "Start validation" }),
      ).toBeEnabled(),
    );
    await view.user.click(
      dialog.getByRole("button", { name: "Start validation" }),
    );
    await screen.findByText(
      "Check launch was not confirmed. Retry resolves the same request.",
    );
    expect(
      dialog.getByRole("textbox", { name: "Assertion to check" }),
    ).toBeDisabled();
    await view.user.click(dialog.getByRole("button", { name: /^Close$/ }));
    await view.user.click(
      screen.getByRole("button", {
        name:
          method === "source" ? "Validate in sources" : "Validate on target",
      }),
    );
    await view.user.click(
      screen.getByRole("button", { name: "Resolve original request" }),
    );
    await screen.findByRole("link", { name: "Open check execution" });
    expect(sent).toHaveLength(2);
    expect(sent[1]).toEqual(sent[0]);
    expect(sent[0]!.key).toBeTruthy();
    expect(sent[0]!.body).toEqual({
      workflow: `finding-${method}-validation@1`,
      findingCheck: {
        findingId: current.findingId,
        revision: current.revision,
        receiptId: current.firstReceiptId,
        assertion: current.title,
        ...(method === "source" ? { source: selectedArchive.artifact } : {}),
      },
    });
  },
);

it("explains an empty history once the last page has loaded", async () => {
  setup(() => {
    throw new Error("Unexpected write");
  });
  expect(
    await screen.findByText("No history recorded for this source."),
  ).toBeVisible();
});

it.each(["valid", "invalid"] as const)(
  "reads a %s historical direct verification without changing the Finding",
  async (state) => {
    const ref = {
      namespace: "finding-history",
      name: "direct",
      revision: "ack-r1",
    };
    const result = {
      ref: {
        namespace: "finding-materials",
        name: "assessment",
        revision: "result-r1",
      },
      mediaType: "application/vnd.contractor.audit.direct-verifications+json",
      digest: DIGEST,
      sizeBytes: 64,
    };
    const contract = {
      ...result,
      ref: { ...result.ref, name: "contract", revision: "contract-r1" },
      mediaType:
        "application/vnd.contractor.audit.direct-verification-contract+json",
    };
    const value = JSON.stringify({
      schema: "contractor.finding.source-history.v1",
      kind: "direct-verification",
      receiptId: current.firstReceiptId,
      original: {
        auditId: "audit-1",
        recordId: "verification-1",
        semanticAssessment: "inconclusive",
      },
      materials: { result, contract: state === "valid" ? contract : {} },
    });
    const metadata = artifactMetadata(ref.namespace, ref.name, {
      artifact: ref,
      frozen: true,
      mediaType: "application/json",
      size: value.length,
    });
    const view = setup(
      () => {
        throw new Error("Unexpected write");
      },
      {
        "GET /v1/projects/{projectId}/finding-sources/{receiptId}/history":
          () => json({ ...page([metadata]), projectRevision: 1 }),
        "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}/metadata":
          () => json(metadata),
        "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}": () =>
          bytes(value, "application/json"),
      },
    );
    await view.user.click(await screen.findByText(/Saved record/));
    if (state === "invalid") {
      expect(
        await screen.findByText(
          "The saved direct verification record is incomplete.",
        ),
      ).toBeVisible();
      expect(
        screen.queryByRole("link", { name: "Verification result" }),
      ).not.toBeInTheDocument();
      return;
    }
    const record = within(
      await screen.findByRole("region", { name: "Direct verification" }),
    );
    expect(record.getByText("Inconclusive")).toBeVisible();
    expect(
      record.getByRole("link", { name: "Verification result" }),
    ).toHaveAttribute(
      "href",
      `/projects/${current.projectId}/artifacts/finding-materials/assessment?revision=result-r1`,
    );
    expect(
      record.getByRole("link", { name: "Verification contract" }),
    ).toHaveAttribute(
      "href",
      `/projects/${current.projectId}/artifacts/finding-materials/contract?revision=contract-r1`,
    );
  },
);

it.each(["http", "source"] as const)(
  "follows an empty history page and selects a lazy exact %s baseline after Run purge",
  async (method) => {
    const resultRef = {
      namespace: "finding-materials",
      name: "baseline",
      revision: "result-r1",
    };
    const ackRef = {
      namespace: "finding-history",
      name: "baseline-ack",
      revision: "ack-r1",
    };
    const result = {
      schema: "contractor.audit.result.v1",
      items: [
        {
          item_key: "finding-check",
          author: "model",
          verdict: "supported",
          rationale: "Observed response",
          tested_conditions: ["Unauthenticated deployment before fix"],
          limitations: ["Other roles unverified"],
          evidence: [
            {
              scope_kind: "project",
              scope_id: current.projectId,
              ref:
                method === "source"
                  ? archive.artifact
                  : {
                      namespace: "finding-materials",
                      name: "capture",
                      revision: "capture-r1",
                    },
              digest: DIGEST,
              media_type:
                method === "source"
                  ? "application/zip"
                  : "application/vnd.contractor.http-exchange+json",
              size_bytes: method === "source" ? archive.size : 256,
            },
          ],
          origin: {
            run_id: "run_baseline",
            finding: {
              findingId: current.findingId,
              revision: current.revision,
              receiptId: current.firstReceiptId,
              assertion: current.title,
              ...(method === "source"
                ? {
                    source: archive.artifact,
                    baseline: current.firstProposal.ref,
                  }
                : {}),
            },
          },
        },
      ],
    };
    const ack = {
      schema: "contractor.finding.source-history.v1",
      kind: "judgment",
      receiptId: current.firstReceiptId,
      runId: "run_baseline",
      link: {
        scope: "project",
        artifact: {
          ref: resultRef,
          digest: DIGEST,
          mediaType: "application/json",
          sizeBytes: JSON.stringify(result).length,
        },
      },
    };
    const documents = [
      { ref: ackRef, value: ack },
      { ref: resultRef, value: result },
    ].map(({ ref, value }) => ({
      text: JSON.stringify(value),
      metadata: artifactMetadata(ref.namespace, ref.name, {
        artifact: ref,
        frozen: true,
        mediaType: "application/json",
        size: JSON.stringify(value).length,
      }),
    }));
    let selection: CreateRunRequest | undefined;
    const view = setup(
      async ({ request }) => {
        selection = await request.json();
        return view.admitted();
      },
      {
        ...(method === "source" ? sourceRoutes() : {}),
        "GET /v1/projects/{projectId}/finding-sources/{receiptId}/history": ({
          url,
        }) =>
          json({
            ...page(
              url.searchParams.has("cursor") ? [documents[0]!.metadata] : [],
              url.searchParams.has("cursor") ? undefined : "next-history",
            ),
            projectRevision: 1,
          }),
        "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}/metadata": ({
          params,
        }) =>
          json(
            documents.find((d) => d.metadata.artifact.name === params.name)!
              .metadata,
          ),
        "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}": ({
          params,
        }) =>
          bytes(
            documents.find((d) => d.metadata.artifact.name === params.name)!
              .text,
            "application/json",
          ),
        "GET /v1/workflows/{name}/versions/{version}": () =>
          json(findingCheckWorkflow(true, method)),
        "GET /v1/runs/{runId}": () => failure(404),
      },
    );
    const more = await screen.findByRole("button", { name: "More history" });
    expect(
      screen.queryByText("No history recorded for this source."),
    ).not.toBeInTheDocument();
    await view.user.click(more);
    expect(
      view.requests.filter((r) => r.url.includes("/artifacts/")),
    ).toHaveLength(0);
    await view.user.click(await screen.findByText(/Saved record/));
    expect(
      await screen.findByText(
        method === "source"
          ? "Claim supported in inspected sources"
          : "Reproduced under tested conditions",
      ),
    ).toBeVisible();
    expect(
      await screen.findByText(
        "Execution unavailable; retained evidence and conclusions remain independent.",
      ),
    ).toBeVisible();
    // A terminal refresh must keep the user's exact disclosure when its page returns.
    await view.user.click(
      screen.getByRole("button", { name: "Refresh history" }),
    );
    await view.user.click(
      await screen.findByRole("button", { name: "More history" }),
    );
    expect(
      await screen.findByRole("heading", {
        name: "Accepted check conclusion",
      }),
    ).toBeVisible();
    if (method === "source") {
      await view.user.click(
        screen.getByText("Compare with selected baseline", { exact: true }),
      );
      expect(
        await screen.findByRole("heading", { name: "Original source claim" }),
      ).toBeVisible();
      expect(
        screen.getByText(
          /A discovery claim is not a prior accepted checking conclusion/,
        ),
      ).toBeVisible();
      expect(
        screen.queryByRole("region", { name: "Baseline" }),
      ).not.toBeInTheDocument();
    }
    await view.user.click(
      screen.getByRole("button", { name: "Retest this result" }),
    );
    const dialog = within(screen.getByRole("dialog"));
    expect(
      dialog.getByText("Unauthenticated deployment before fix"),
    ).toBeVisible();
    expect(
      dialog.getByRole("textbox", { name: "Assertion to check" }),
    ).toBeDisabled();
    if (method === "source") {
      expect(
        dialog.getByRole("button", { name: "Start retest" }),
      ).toBeDisabled();
      expect(dialog.getByText(/Baseline source:/)).toHaveTextContent(
        archive.artifact.revision,
      );
      await chooseSourceVersion(view);
    }
    await waitFor(() =>
      expect(
        dialog.getByRole("button", { name: "Start retest" }),
      ).toBeEnabled(),
    );
    await view.user.click(dialog.getByRole("button", { name: "Start retest" }));
    await waitFor(() =>
      expect(selection?.findingCheck?.baseline).toEqual(ackRef),
    );
    expect(selection?.workflow).toBe(`finding-${method}-retest@1`);
    expect(selection?.findingCheck?.source).toEqual(
      method === "source" ? selectedArchive.artifact : undefined,
    );
    expect(selection?.artifacts).toBeUndefined();
    expect(selection?.parameters).toBeUndefined();
  },
);

it("retests an original discovery with its immutable proposal and an explicitly chosen source version", async () => {
  const source = findingSource(current, {
    origin: {
      ...findingSource(current).origin,
      workflow: {
        ...findingSource(current).origin.workflow,
        name: "source-findings-review",
        version: "1",
        configurationRef: { name: "source-findings-review", version: "1" },
      },
    },
  });
  let selection: CreateRunRequest | undefined;
  const view = setup(
    async ({ request }) => {
      selection = await request.json();
      return view.admitted();
    },
    {
      ...sourceRoutes(),
      "GET /v1/projects/{projectId}/finding-sources/{receiptId}": () =>
        json(source),
    },
  );
  await view.user.click(
    await screen.findByRole("button", {
      name: "Retest source discovery",
    }),
  );
  const dialog = within(
    screen.getByRole("dialog", { name: "Retest in sources" }),
  );
  expect(
    dialog.getByRole("textbox", { name: "Assertion to check" }),
  ).toBeDisabled();
  expect(dialog.getByRole("button", { name: "Start retest" })).toBeDisabled();
  await chooseSourceVersion(view);
  await waitFor(() =>
    expect(dialog.getByRole("button", { name: "Start retest" })).toBeEnabled(),
  );
  await view.user.click(dialog.getByRole("button", { name: "Start retest" }));
  await waitFor(() =>
    expect(selection?.findingCheck?.baseline).toEqual(
      source.projectProposal!.ref,
    ),
  );
  expect(selection?.findingCheck?.source).toEqual(selectedArchive.artifact);
  expect(selection?.findingCheck?.assertion).toBe(source.document.title);
  expect(selection?.workflow).toBe("finding-source-retest@1");
});

it("requires an explicit refreshed selection after a revision conflict", async () => {
  const sent: { key: string | null; body: CreateRunRequest }[] = [];
  const view = setup(async ({ request }) => {
    sent.push({
      key: request.headers.get("Idempotency-Key"),
      body: await request.json(),
    });
    return sent.length === 1 ? conflict() : view.admitted();
  });
  const dialog = await launchDialog(view);
  await view.user.click(
    dialog.getByRole("button", { name: "Start validation" }),
  );
  await waitFor(() =>
    expect(
      dialog.getByRole("button", { name: "Resolve original request" }),
    ).toBeDisabled(),
  );
  view.revision();
  await view.user.click(
    dialog.getByRole("button", { name: "Refresh selection" }),
  );
  await waitFor(() =>
    expect(
      dialog.getByRole("button", { name: "Start validation" }),
    ).toBeEnabled(),
  );
  expect(sent).toHaveLength(1);
  await view.user.click(
    dialog.getByRole("button", { name: "Start validation" }),
  );
  await screen.findByRole("link", { name: "Open check execution" });
  expect(sent[1]!.body.findingCheck?.revision).toBe(current.revision + 1);
  expect(sent[1]!.key).not.toBe(sent[0]!.key);
});

it("keeps cancellation active until the Run owner reports termination and refreshes history", async () => {
  const view = setup(() => view.admitted());
  const dialog = await launchDialog(view);
  await view.user.click(
    dialog.getByRole("button", { name: "Start validation" }),
  );
  await view.user.click(
    await screen.findByRole("button", { name: "Stop check" }),
  );
  expect(
    await screen.findByRole("button", { name: "Cancellation requested" }),
  ).toBeDisabled();
  expect(
    screen.getByRole("region", { name: "Finding check execution" }),
  ).toHaveTextContent("cancelling");
  const reads = view.sent(
    "GET",
    "/v1/projects/project_check/finding-sources/" +
      current.firstReceiptId +
      "/history",
  ).length;
  view.settle();
  await act(async () => {
    await view.queryClient.invalidateQueries({
      queryKey: queryKeys.runs.detail("run_check"),
    });
  });
  await waitFor(() =>
    expect(
      view.sent(
        "GET",
        "/v1/projects/project_check/finding-sources/" +
          current.firstReceiptId +
          "/history",
      ).length,
    ).toBeGreaterThan(reads),
  );
  expect(
    screen.queryByRole("button", { name: "Cancellation requested" }),
  ).not.toBeInTheDocument();
});

it("explains missing current profiles without launching target work", async () => {
  const view = setup(
    () => {
      throw new Error("No launch is authorized without a profile");
    },
    {
      "GET /v1/workflows/{name}/versions/{version}": () => failure(404),
    },
  );
  await view.user.click(
    await screen.findByRole("button", { name: "Validate on target" }),
  );
  const dialog = within(screen.getByRole("dialog"));
  expect(
    await dialog.findByText("Current check prerequisites are unavailable."),
  ).toBeVisible();
  expect(
    dialog.getByRole("button", { name: "Start validation" }),
  ).toBeDisabled();
  expect(
    dialog.getByRole("link", {
      name: "Review the Project target and identity",
    }),
  ).toHaveAttribute("href", "/projects/project_check/settings");
  expect(view.sent("POST", "/v1/projects/project_check/runs")).toHaveLength(0);
});

it.each(["valid", "incomplete"] as const)(
  "opens %s tool call history from the exact project revision",
  async (state) => {
    const ref = {
      namespace: "finding-history",
      name: "operations",
      revision: "history-r1",
    };
    const value = JSON.stringify({
      ...operationCase.history,
      receiptId: current.firstReceiptId,
      operations:
        state === "valid"
          ? operationCase.history.operations
          : [
              {
                ...operationCase.history.operations[0],
                ref: {
                  namespace: "finding-materials",
                  name: "operation-example",
                },
              },
            ],
    });
    const metadata = artifactMetadata(ref.namespace, ref.name, {
      artifact: ref,
      frozen: true,
      mediaType: "application/json",
      size: value.length,
    });
    const view = setup(
      () => {
        throw new Error("Unexpected write");
      },
      {
        "GET /v1/projects/{projectId}/finding-sources/{receiptId}/history":
          () => json({ ...page([metadata]), projectRevision: 1 }),
        "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}/metadata":
          () => json(metadata),
        "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}": () =>
          bytes(value, "application/json"),
      },
    );
    await view.user.click(await screen.findByText(/Saved record/));
    if (state === "valid") {
      const link = await screen.findByRole("link", {
        name: "Open saved call 1",
      });
      expect(link.getAttribute("href")).toContain("retained-r1");
      expect(link.getAttribute("href")).toContain("operation-example");
    } else {
      expect(
        await screen.findByText("The saved tool records are incomplete."),
      ).toBeVisible();
      expect(
        screen.queryByRole("link", { name: "Open saved call 1" }),
      ).toBeNull();
    }
  },
);
