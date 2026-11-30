import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { LoadedArtifactPreview } from "../view";
import { createArtifactPreviewPlan } from "../plan";

it("opens saved hypotheses and preserves their exact authored source", async () => {
  const source = JSON.stringify(
    {
      schema: "contractor.audit.proposals.v1",
      hypotheses: {
        first: {
          statement: "Compare saved versions",
          grounds: "Recorded changes",
          scope: { component: "Reader" },
        },
      },
      work: [],
    },
    null,
    2,
  );
  render(
    <LoadedArtifactPreview
      mediaType="application/json"
      source={source}
      result
    />,
  );
  const heading = await screen.findByRole("heading", {
    name: "Audit proposals",
  });
  expect(heading).toBeVisible();
  expect(screen.getByText("Recorded changes")).toBeVisible();
  await userEvent.click(screen.getByRole("tab", { name: "Source" }));
  expect(
    screen.getByRole("tabpanel", { name: "Source" }).querySelector("pre")
      ?.textContent,
  ).toBe(source);
});

it("keeps authored conclusions distinct from accepted results", async () => {
  const item = {
    item_key: "observed",
    rationale: "Visible in the saved excerpt",
    evidence: [],
    limitations: ["Only one file"],
    tested_conditions: [],
  };
  render(
    <LoadedArtifactPreview
      mediaType="application/json"
      source={JSON.stringify({
        schema: "contractor.audit.conclusions.v1",
        items: [item],
      })}
    />,
  );
  const summary = await screen.findByRole("region", {
    name: "Model conclusions",
  });
  expect(within(summary).getByText(item.rationale)).toBeVisible();
  expect(within(summary).getByText("Only one file")).toBeVisible();
  await expect(
    createArtifactPreviewPlan(
      "application/json",
      '{"schema":"contractor.audit.conclusions.v1","items":[{}]}',
      true,
    ),
  ).resolves.toEqual({ kind: "invalid-audit-output" });
});

it("pages nested output fields, renders literal text and leaves ordinary material on Source", async () => {
  const values = Array.from({ length: 14 }, (_, i) => "literal <img> " + i);
  const source = JSON.stringify({ observed: values });
  await expect(
    createArtifactPreviewPlan("application/json", source),
  ).resolves.toEqual({ kind: "source" });
  render(
    <LoadedArtifactPreview
      mediaType="application/json"
      source={source}
      result
    />,
  );
  const root = await screen.findByRole("region", { name: "Result fields" });
  expect(within(root).getByText(values[0]!)).toBeVisible();
  expect(within(root).queryByText(values[13]!)).toBeNull();
  await userEvent.click(within(root).getByRole("button", { name: "Next" }));
  expect(within(root).getByText(values[13]!)).toBeVisible();
  expect(root.querySelector("img")).toBeNull();
});
