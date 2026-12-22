import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";

import { renderApplication } from "../../test/application";
import { stageContract, workflowSummary } from "../../test/builders-execution";
import { failure, json, page } from "../../test/responses";
import { deferred } from "../../test/deferred";
import { StageMaterials } from "./data-flow";
import { flowFixture } from "./flow-fixture.test-support";

const detail = "GET /v1/workflows/{name}/versions/{version}";
const path = "/catalog/workflows/timetable/";
const summary = "Agents, execution settings and transitions";

it("keeps memory separate from material bindings and follows the exact route", async () => {
  const user = userEvent.setup();
  const { router } = renderApplication(path + "1", {
    server: {
      "GET /v1/workflows": () =>
        json(page(["1", "2"].map((v) => workflowSummary(flowFixture(v))))),
      [detail]: ({ params }) => json(flowFixture(params.version)),
    },
  });
  await user.click(await screen.findByText(summary));
  expect(screen.getAllByText("journal")).toHaveLength(1);
  expect(screen.getByText("inputs/source → original")).toBeVisible();
  expect(screen.getByText("plan/notes → draft")).toBeVisible();
  expect(screen.queryByText("review → outputs/published")).toBeNull();
  const second = screen.getByText("measure", {
    selector: ".workflow-stage-name code",
  });
  await user.click(second);
  expect(await screen.findByText("review → outputs/published")).toBeVisible();
  expect(screen.getByText("plan/notes → previous")).toBeVisible();
  expect(screen.getByText("Input · optional · previous")).toBeVisible();
  expect(screen.getByText("Eligible for Project publication")).toBeVisible();
  expect(screen.getAllByText("journal")).toHaveLength(2);
  expect(screen.getByText("Worker session · shared")).toBeVisible();
  expect(screen.getAllByText("analyst@1")[0]).toHaveAttribute(
    "href",
    "/catalog/agents/analyst/1",
  );
  await act(() => router.navigate(path + "2"));
  await waitFor(() => expect(screen.queryByText("journal")).toBeNull());
  await user.click(await screen.findByText(summary));
  expect(screen.getAllByText(/defaults to materials/)).toHaveLength(1);
});

it("uses the selected contract after an inventory error, expanding only visible mappings", async () => {
  const workflow = flowFixture();
  for (let n = 0; n < 143; n++)
    workflow.stages["branch-" + n] = stageContract({
      contextArtifacts: {
        alias: { namespace: "plan", name: "notes", required: true },
      },
    });
  renderApplication(path + "1", {
    server: {
      "GET /v1/workflows": () =>
        failure(503, "storage_transaction_conflict", "Unavailable"),
      [detail]: () => json(workflow),
    },
  });
  await userEvent.setup().click(await screen.findByText(summary));
  expect(document.querySelectorAll(".workflow-stage")).toHaveLength(145);
  expect(screen.queryByText("plan/notes → alias")).toBeNull();
  expect(screen.getByText("plan/notes → draft")).toBeVisible();
});

it("ignores an earlier version that arrives after navigation", async () => {
  const slow = deferred<Response>();
  const started = deferred();
  const { router } = renderApplication(path + "1", {
    server: {
      "GET /v1/workflows": () => json(page([])),
      [detail]: ({ params }) => {
        if (params.version === "1") {
          started.resolve();
          return slow.promise;
        }
        return json(flowFixture("2"));
      },
    },
  });
  await started.promise;
  await act(() => router.navigate(path + "2"));
  await userEvent.setup().click(await screen.findByText(summary));
  await act(async () => {
    slow.resolve(json(flowFixture()));
    await slow.promise;
  });
  expect(screen.queryByText("journal")).toBeNull();
  expect(screen.getByText(/defaults to materials/)).toBeVisible();
});

it("keeps an absent source distinct from an explicit operation binding", () => {
  const result = { required: true, mediaTypes: ["application/zip"] };
  render(
    <StageMaterials
      stage={stageContract({
        resultArtifacts: {
          tree: result,
          copy: { ...result, from: { namespace: "result", name: "saved" } },
        },
        workflowOutputs: { first: "tree", second: "copy" },
      })}
      outputs={{ first: result, second: result }}
    />,
  );
  expect(screen.getByText("Workspace export → tree")).toBeVisible();
  expect(screen.getByText("result/saved → copy")).toBeVisible();
  expect(screen.getByText("tree → outputs/first")).toBeVisible();
  expect(screen.getAllByText("Run output only")).toHaveLength(2);
});
