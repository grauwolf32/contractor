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

it("keeps the identical launch after a lost reply and dialog closing", async () => {
  const sent: { key: string | null; body: unknown }[] = [];
  const view = setup(async ({ request }) => {
    sent.push({
      key: request.headers.get("Idempotency-Key"),
      body: await request.json(),
    });
    if (sent.length === 1) throw new TypeError("Lost committed reply");
    return view.admitted();
  });
  const dialog = await launchDialog(view);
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
    screen.getByRole("button", { name: "Validate on target" }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Resolve original request" }),
  );
  await screen.findByRole("link", { name: "Open check execution" });
  expect(sent).toHaveLength(2);
  expect(sent[1]).toEqual(sent[0]);
  expect(sent[0]!.key).toBeTruthy();
  expect(sent[0]!.body).toEqual({
    workflow: "finding-http-validation@1",
    findingCheck: {
      findingId: current.findingId,
      revision: current.revision,
      receiptId: current.firstReceiptId,
      assertion: current.title,
    },
  });
});

it("follows an empty history page and selects a lazy exact baseline after Run purge", async () => {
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
            ref: {
              namespace: "finding-materials",
              name: "capture",
              revision: "capture-r1",
            },
            digest: DIGEST,
            media_type: "application/vnd.contractor.http-exchange+json",
            size_bytes: 256,
          },
        ],
        origin: {
          run_id: "run_baseline",
          finding: {
            findingId: current.findingId,
            revision: current.revision,
            receiptId: current.firstReceiptId,
            assertion: current.title,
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
          documents.find((d) => d.metadata.artifact.name === params.name)!.text,
          "application/json",
        ),
      "GET /v1/workflows/{name}/versions/{version}": () =>
        json(findingCheckWorkflow(true)),
      "GET /v1/runs/{runId}": () => failure(404),
    },
  );
  await view.user.click(
    await screen.findByRole("button", { name: "More history" }),
  );
  expect(
    view.requests.filter((r) => r.url.includes("/artifacts/")),
  ).toHaveLength(0);
  await view.user.click(await screen.findByText(/Saved record/));
  expect(
    await screen.findByText("Reproduced under tested conditions"),
  ).toBeVisible();
  expect(
    await screen.findByText(
      "Execution unavailable; retained evidence and conclusions remain independent.",
    ),
  ).toBeVisible();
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
  await waitFor(() =>
    expect(dialog.getByRole("button", { name: "Start retest" })).toBeEnabled(),
  );
  await view.user.click(dialog.getByRole("button", { name: "Start retest" }));
  await waitFor(() =>
    expect(selection?.findingCheck?.baseline).toEqual(ackRef),
  );
  expect(selection?.workflow).toBe("finding-http-retest@1");
  expect(selection?.artifacts).toBeUndefined();
  expect(selection?.parameters).toBeUndefined();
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
      exact: true,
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
