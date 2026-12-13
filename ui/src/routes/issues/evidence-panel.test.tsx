import { screen, waitFor } from "@testing-library/react";
import { expect, it } from "vitest";
import { HTTP_EXCHANGE_MEDIA_TYPE } from "../../api/artifacts";
import { renderWithAPI } from "../../test/render";
import { EvidencePanel, SourceEvidence } from "./evidence-panel";
import { fakeServer } from "../../test/fake-server";
import { json, bytes } from "../../test/responses";
import { artifactMetadata, finding, findingSource } from "../../test/builders";

it.each([false, true])(
  "always opens the exact retained Project evidence (source deleted=%s)",
  (runDeleted) => {
    const value = finding("project-kept", "finding-test");
    const file = {
      ref: {
        namespace: "finding-materials",
        name: "saved-exchange",
        revision: "exact-kept",
      },
      digest: "sha256:" + "a".repeat(64),
      mediaType: HTTP_EXCHANGE_MEDIA_TYPE,
      sizeBytes: 100,
    };
    const source = findingSource(
      value,
      { projectEvidence: [file] },
      { evidence_ids: ["evidence-1"] },
    );
    source.origin.runDeleted = runDeleted;
    renderWithAPI(<SourceEvidence source={source} />);
    expect(
      screen.getByRole("link", { name: "Open HTTP exchange" }),
    ).toHaveAttribute(
      "href",
      "/projects/project-kept/artifacts/finding-materials/saved-exchange?revision=exact-kept",
    );
  },
);
it("reads a separate immutable source receipt for the canonical Finding", async () => {
  const value = finding("project", "finding");
  const source = findingSource(
    value,
    {},
    { locations: [{ file: "orders.py", line: 42 }] },
  );
  const server = fakeServer({
    "GET /v1/projects/{projectId}/finding-sources/{receiptId}": ({
      params,
    }) => {
      expect(params).toEqual({
        projectId: "project",
        receiptId: value.firstReceiptId,
      });
      return json(source);
    },
  });
  renderWithAPI(<EvidencePanel finding={value} />, { server });
  expect(await screen.findByText("orders.py:42")).toBeVisible();
  expect(server.requests).toHaveLength(1);
});
it("loads only two small source snippets when the source retains 256 files", async () => {
  const source = findingSource(
    finding("project_shop", "issue-product-search-sql"),
  );
  source.projectEvidence = Array.from({ length: 256 }, (_, index) => ({
    ref: {
      namespace: "finding-materials",
      name: `source-${index}`,
      revision: "exact-source",
    },
    digest: "sha256:" + "a".repeat(64),
    mediaType: "text/plain",
    sizeBytes: 12,
  }));
  source.document.evidence_ids = source.projectEvidence.map(
    (file) => file.ref.name,
  );
  const server = fakeServer({}, (_request, url) => {
    expect(url.pathname).toContain("/projects/project_shop/artifacts/");
    const name = url.pathname
      .replace(/\/metadata$/, "")
      .split("/")
      .at(-1)!;
    const file = source.projectEvidence!.find(
      (item) => item.ref.name === name,
    )!;
    expect(["source-0", "source-1"]).toContain(file.ref.name);
    return url.pathname.endsWith("/metadata")
      ? json(
          artifactMetadata(file.ref.namespace, file.ref.name, {
            artifact: file.ref,
            mediaType: "text/plain",
            size: 12,
          }),
        )
      : bytes("saved source", "text/plain");
  });
  const { container } = renderWithAPI(<SourceEvidence source={source} />, {
    server,
  });
  await waitFor(() => {
    const previews = container.querySelectorAll(
      ".issues-evidence-preview pre.artifact-preview",
    );
    expect(previews).toHaveLength(2);
    expect(previews[0]?.textContent).toBe("saved source");
    expect(previews[1]?.textContent).toBe("saved source");
  });
  expect(
    server.requests.filter((request) =>
      new URL(request.url).pathname.includes("/artifacts/"),
    ),
  ).toHaveLength(4);
  const previewButtons = Array.from(
    container.querySelectorAll("button"),
  ).filter((button) => button.textContent === "Preview");
  expect(previewButtons).toHaveLength(254);
});

it("shows each HTTP exchange with its own outcome and masked credentials", async () => {
  const { default: userEvent } = await import("@testing-library/user-event");
  const source = findingSource(
    finding("project", "multi-http"),
    {},
    {
      http_exchanges: [1, 2].map((request_id) => ({
        request_id,
        request_tag: `capture-${request_id}`,
        attempts: [
          {
            method: "GET",
            url: `https://target.test/${request_id === 1 ? "control" : "probe"}`,
            headers: [{ name: "Authorization", value: `secret-${request_id}` }],
            body_base64: "",
            status: request_id === 1 ? 403 : 200,
          },
        ],
      })),
    },
  );
  const user = userEvent.setup();
  renderWithAPI(<SourceEvidence source={source} />);
  expect(
    screen.getByRole("heading", { name: "Captured HTTP exchanges" }),
  ).toBeVisible();
  for (const id of [1, 2])
    await user.click(
      screen.getByText(`Captured HTTP evidence · request ${id}`),
    );
  expect(screen.getByText("HTTP 403")).toBeVisible();
  expect(screen.getByText("HTTP 200")).toBeVisible();
  expect(
    screen.queryByText("No HTTP exchanges were captured for this record."),
  ).not.toBeInTheDocument();
  expect(screen.queryByText("secret-1")).not.toBeInTheDocument();
  expect(screen.queryByText("secret-2")).not.toBeInTheDocument();
  await user.click(
    screen.getAllByRole("button", { name: "Show Authorization value" })[1]!,
  );
  expect(screen.getByText("secret-2")).toBeVisible();
  expect(screen.queryByText("secret-1")).not.toBeInTheDocument();
});

it("retains two HTTP files without claiming captures are absent when no inline preview exists", () => {
  const source = findingSource(
    finding("project", "caido-files"),
    {
      projectEvidence: [1, 2].map((number) => ({
        ref: {
          namespace: "finding-materials",
          name: `capture-${number}`,
          revision: "r1",
        },
        digest: "sha256:" + "a".repeat(64),
        mediaType: HTTP_EXCHANGE_MEDIA_TYPE,
        sizeBytes: 100,
      })),
    },
    { evidence_ids: ["evidence-1", "evidence-2"] },
  );
  renderWithAPI(<SourceEvidence source={source} />);
  expect(
    screen.getAllByRole("link", { name: "Open HTTP exchange" }),
  ).toHaveLength(2);
  expect(
    screen.queryByText("No HTTP exchanges were captured for this record."),
  ).not.toBeInTheDocument();
});
