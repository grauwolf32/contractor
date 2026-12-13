import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import results from "../../../../../api/testdata/audit-common/results.json";
import { LoadedArtifactPreview } from "../view";
import { createArtifactPreviewPlan } from "../plan";

const document = results.cases.find(
  (c) => c.name === "supported-bug-claim",
)!.expected!;
const item = document.items[0]!;
const source = (value: unknown) => (
  <LoadedArtifactPreview
    mediaType="application/json"
    source={JSON.stringify(value)}
  />
);

describe("saved check result preview", () => {
  it("discloses each item of a batch independently and retains the original JSON", async () => {
    const user = userEvent.setup();
    const observation = { ...item, verdict: undefined };
    const batch = {
      ...document,
      items: [
        item,
        { ...observation, item_key: "notes", rationale: "Recorded notes." },
      ],
    };
    render(source(batch));
    expect(await screen.findByText("Supported")).toBeVisible();
    expect(screen.getByText("Observations")).toBeVisible();
    expect(screen.queryByText(item.rationale)).not.toBeInTheDocument();
    await user.click(screen.getByText("notes", { exact: true }));
    expect(await screen.findByText("Recorded notes.")).toBeVisible();
    expect(screen.queryByText(item.rationale)).not.toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Source" }));
    expect(
      screen.getByRole("tabpanel", { name: "Source" }).querySelector("pre")
        ?.textContent,
    ).toBe(JSON.stringify(batch));
  });
  it("replaces the previous conclusion immediately when switching revisions", async () => {
    const finding = {
      findingId: "finding-1",
      receiptId: "receipt-1",
      revision: 1,
      assertion: "The recorded currency is USD.",
    };
    const first = {
      ...document,
      items: [{ ...item, origin: { run_id: "run-1", finding } }],
    };
    const { rerender } = render(source(first));
    expect(
      await screen.findByText("Reproduced under tested conditions"),
    ).toBeVisible();
    const archive = { namespace: "inputs", name: "ledger", revision: "r2" };
    rerender(
      source({
        ...document,
        items: [
          {
            ...item,
            verdict: "refuted",
            origin: {
              run_id: "run-2",
              finding: {
                ...finding,
                source: archive,
                baseline: {
                  namespace: "history",
                  name: "comparison",
                  revision: "r1",
                },
              },
            },
          },
        ],
      }),
    );
    expect(
      screen.queryByText("Reproduced under tested conditions"),
    ).not.toBeInTheDocument();
    expect(
      await screen.findByText("Refuted under inspected source conditions"),
    ).toBeVisible();
    expect(screen.getByText("inputs/ledger@r2")).toBeVisible();
    await userEvent.click(screen.getByText("Baseline record"));
    expect(screen.getByText("history/comparison@r1")).toBeVisible();
  });
  it.each([
    { ...document, items: [] },
    { ...document, schema: "contractor.audit.result.v2" },
  ])(
    "keeps an unsupported or invalid document on Source without reporting a verdict",
    async (bad) => {
      render(source(bad));
      expect(await screen.findByRole("alert")).toHaveTextContent(
        "invalid or unsupported",
      );
      expect(screen.queryByText("Supported")).not.toBeInTheDocument();
      await userEvent.click(screen.getByRole("tab", { name: "Source" }));
      expect(
        screen.getByRole("tabpanel", { name: "Source" }).querySelector("pre")
          ?.textContent,
      ).toBe(JSON.stringify(bad));
    },
  );
  it("leaves ordinary JSON and plain text on Source", async () => {
    expect(
      await createArtifactPreviewPlan("application/json", '{"items":[]}'),
    ).toEqual({ kind: "source" });
    expect(
      await createArtifactPreviewPlan("text/plain", JSON.stringify(document)),
    ).toEqual({ kind: "source" });
  });
});
