import { screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { expect, it, vi } from "vitest";
import cases from "../../../../api/testdata/public/finding-duplicate-review-cases.json";
import type { ProjectFindingSummary } from "../../api/audits";
import { conforming, NOW } from "../../test/builders";
import { fakeServer } from "../../test/fake-server";
import { renderWithAPI } from "../../test/render";
import { failure, json, preconditionFailed } from "../../test/responses";
import { MAX_DUPLICATE_SELECTION } from "../../api/finding-duplicates";
import { DuplicateReview } from "./duplicate-review";

const members = ["finding-a", "finding-b", "finding-c"].map((findingId, i) => ({
  findingId,
  revision: 1,
  title: i === 1 ? cases[0]!.right.title : cases[0]!.left.title,
  description: "A saved claim with independent evidence.",
  subject: null,
  locations: [{ url: "https://app.test/return", method: "GET" }],
  truncated: false,
  standardRefs: [],
}));
function findings(): ProjectFindingSummary[] {
  return members.map((item) =>
    conforming("ProjectFindingSummary", {
      findingId: item.findingId,
      projectId: "project-one",
      title: item.title,
      titleTruncated: false,
      subjectKind: "",
      subjectKey: "",
      subjectTruncated: false,
      severitySuggestion: "medium",
      state: null,
      analystVerdict: null,
      analystSeverity: null,
      duplicateTargetId: null,
      revision: 1,
      createdAt: NOW,
      updatedAt: NOW,
    }),
  );
}
function review() {
  return conforming("FindingDuplicateReviewResult", {
    projectRevision: 7,
    selectedCount: 3,
    groups: [
      {
        members,
        pairs: members.slice(1).map((item) => ({
          leftId: "finding-a",
          rightId: item.findingId,
          reasons: [
            "Same HTTP path: https://app.test/return",
            "Shared title terms: redirect, destination",
          ],
        })),
      },
    ],
  });
}
it("reviews explained groups, excludes a member and confirms one atomic command", async () => {
  let body: Record<string, unknown> | undefined;
  const refresh = vi.fn();
  const server = fakeServer({
    "POST /v1/projects/{projectId}/findings/duplicate-review": () =>
      json(review()),
    "POST /v1/projects/{projectId}/findings/duplicates": async ({
      request,
    }) => {
      body = await request.json();
      return json({
        target: { findingId: "finding-b", revision: 1 },
        members: [{ findingId: "finding-c", revision: 2 }],
        replayed: false,
      });
    },
  });
  const view = renderWithAPI(
    <DuplicateReview
      projectId="project-one"
      findings={findings()}
      onRefresh={refresh}
    />,
    { server },
  );
  await view.user.click(
    screen.getByRole("button", { name: "Review duplicates" }),
  );
  expect(screen.getByText(/3 selected of 3 loaded/)).toBeInTheDocument();
  await view.user.click(
    screen.getByRole("button", { name: "Find possible duplicates" }),
  );
  await screen.findByText("Same HTTP path: https://app.test/return");
  await view.user.selectOptions(screen.getByRole("combobox"), "finding-b");
  // The chosen target always stays included. Exclude the former target.
  const boxes = screen.getAllByRole("checkbox");
  await view.user.click(boxes[3]!);
  await view.user.type(
    screen.getByRole("textbox"),
    "Same destination validation rule and operation.",
  );
  await view.user.click(
    screen.getByRole("button", { name: "Mark 1 as duplicates" }),
  );
  await screen.findByText(/Saved 1 duplicate decisions/);
  expect(body).toEqual({
    target: { findingId: "finding-b", revision: 1 },
    members: [{ findingId: "finding-c", revision: 1 }],
    rationale: "Same destination validation rule and operation.",
  });
  await waitFor(() => expect(refresh).toHaveBeenCalled());
});

it("retains the exact body and key after an ambiguous failure", async () => {
  const writes: { body: unknown; key: string | null }[] = [];
  const server = fakeServer({
    "POST /v1/projects/{projectId}/findings/duplicate-review": () =>
      json(review()),
    "POST /v1/projects/{projectId}/findings/duplicates": async ({
      request,
    }) => {
      writes.push({
        body: await request.json(),
        key: request.headers.get("Idempotency-Key"),
      });
      return failure(
        503,
        "storage_transaction_conflict",
        "Retry the saved decision",
      );
    },
  });
  function Subject() {
    const [rows, setRows] = useState(findings);
    return (
      <>
        <button
          onClick={() =>
            setRows(rows.map((item) => ({ ...item, revision: 2 })))
          }
        >
          Update findings
        </button>
        <DuplicateReview
          projectId="project-one"
          findings={rows}
          onRefresh={vi.fn()}
        />
      </>
    );
  }
  const view = renderWithAPI(<Subject />, { server });
  await view.user.click(
    screen.getByRole("button", { name: "Review duplicates" }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Find possible duplicates" }),
  );
  await screen.findByRole("textbox");
  await view.user.type(screen.getByRole("textbox"), "Matching evidence.");
  await view.user.click(
    screen.getByRole("button", { name: "Mark 2 as duplicates" }),
  );
  await screen.findByRole("button", { name: "Retry this decision" });
  expect(screen.getByRole("combobox")).toBeDisabled();
  expect(screen.getByRole("textbox")).toBeDisabled();
  for (const box of screen.getAllByRole("checkbox").slice(3))
    expect(box).toBeDisabled();
  await view.user.click(
    screen.getByRole("button", { name: "Update findings" }),
  );
  await view.user.click(
    await screen.findByRole("button", { name: "Retry this decision" }),
  );
  await waitFor(() => expect(writes).toHaveLength(2));
  expect(writes[0]!.key).toBeTruthy();
  expect(writes[1]).toEqual(writes[0]);
});

it("can close review after refreshed decisions leave only the original eligible", async () => {
  function Subject() {
    const [rows, setRows] = useState(findings);
    return (
      <>
        <button
          onClick={() =>
            setRows(
              rows.map((item, i) => ({
                ...item,
                duplicateTargetId: i === 0 ? null : "finding-a",
                revision: i === 0 ? 1 : 2,
              })),
            )
          }
        >
          Update findings
        </button>
        <DuplicateReview
          projectId="project-one"
          findings={rows}
          onRefresh={vi.fn()}
        />
      </>
    );
  }
  const view = renderWithAPI(<Subject />);
  await view.user.click(
    screen.getByRole("button", { name: "Review duplicates" }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Update findings" }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Close duplicate review" }),
  );
  expect(
    screen.getByRole("button", { name: "Review duplicates" }),
  ).toBeDisabled();
  expect(screen.queryByText(/selected of/)).toBeNull();
});

it("requires a fresh review when a member revision changed", async () => {
  const server = fakeServer({
    "POST /v1/projects/{projectId}/findings/duplicate-review": () =>
      json(review()),
    "POST /v1/projects/{projectId}/findings/duplicates": () =>
      preconditionFailed(),
  });
  const view = renderWithAPI(
    <DuplicateReview
      projectId="project-one"
      findings={findings()}
      onRefresh={vi.fn()}
    />,
    { server },
  );
  await view.user.click(
    screen.getByRole("button", { name: "Review duplicates" }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Find possible duplicates" }),
  );
  await screen.findByRole("textbox");
  await view.user.type(screen.getByRole("textbox"), "Matching evidence.");
  await view.user.click(
    screen.getByRole("button", { name: "Mark 2 as duplicates" }),
  );
  await screen.findByText(/Selected findings changed/);
  expect(
    screen.queryByRole("button", { name: "Retry this decision" }),
  ).toBeNull();
});

it("bounds an explicit selection when more than 64 findings are loaded", async () => {
  expect(MAX_DUPLICATE_SELECTION).toBe(cases[0]!.maximumSelection);
  const many = Array.from({ length: 65 }, (_, i) => ({
    ...findings()[0]!,
    findingId: `finding-${i}`,
    title: `Possible issue ${i}`,
  }));
  let count = 0;
  const server = fakeServer({
    "POST /v1/projects/{projectId}/findings/duplicate-review": async ({
      request,
    }) => {
      count = (await request.json()).findings.length;
      return json({ projectRevision: 1, selectedCount: count, groups: [] });
    },
  });
  const view = renderWithAPI(
    <DuplicateReview
      projectId="project-one"
      findings={many}
      onRefresh={vi.fn()}
    />,
    { server },
  );
  await view.user.click(
    screen.getByRole("button", { name: "Review duplicates" }),
  );
  expect(screen.getByText(/64 selected of 65 loaded/)).toBeInTheDocument();
  await view.user.click(screen.getByText("Choose possible issues"));
  const boxes = screen.getAllByRole("checkbox");
  expect(boxes[64]).toBeDisabled();
  await view.user.click(boxes[0]!);
  expect(boxes[64]).not.toBeDisabled();
  await view.user.click(boxes[64]!);
  await view.user.click(
    screen.getByRole("button", { name: "Find possible duplicates" }),
  );
  await screen.findByText(/No candidate groups found/);
  expect(count).toBe(64);
});
