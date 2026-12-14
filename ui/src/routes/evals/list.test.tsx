import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";

import { renderApplication } from "../../test/application";
import { createEvalFixture } from "../../test/evals-fixture";
import { evalServer, stubEvalBrowser } from "./test-support";

beforeEach(stubEvalBrowser);

function start(fixture: ReturnType<typeof createEvalFixture>, path: string) {
  return renderApplication(path, { server: evalServer(fixture) }).router;
}

function preview() {
  return screen.getByRole("region", { name: "Experiment" });
}

describe("Experiments list", () => {
  it("keeps the selection in the URL and previews the selected experiment", async () => {
    const fixture = createEvalFixture({ prepared: true });
    const user = userEvent.setup();
    const router = start(fixture, "/evals?projectId=evaluation-1");
    const list = await screen.findByRole("region", { name: "Experiments" });
    expect(
      within(list).getByRole("heading", { level: 1, name: "Experiments" }),
    ).toBeVisible();
    expect(
      screen.getByRole("link", { name: "Leaderboard" }),
    ).toBeInTheDocument();

    const row = await within(list).findByRole("link", {
      name: "Trace instructions",
    });
    expect(row).toHaveAttribute(
      "href",
      "/evals?projectId=evaluation-1&experiment=experiment-1",
    );
    expect(
      within(list).getByText("Ready to start", { selector: "strong" }),
    ).toBeInTheDocument();
    expect(within(list).getByText("Inconclusive")).toBeInTheDocument();
    await user.click(row);
    await waitFor(() =>
      expect(router.state.location.search).toBe(
        "?projectId=evaluation-1&experiment=experiment-1",
      ),
    );
    const cost = await within(preview()).findByRole("region", {
      name: "Experiment LLM cost",
    });
    expect(
      await within(cost).findByText("No executions started"),
    ).toBeVisible();
    expect(
      screen.getByRole("link", { name: "Trace instructions" }),
    ).toHaveAttribute("aria-current", "true");

    const detail = preview();
    expect(
      await within(detail).findByRole("heading", {
        name: "Trace instructions",
      }),
    ).toBeVisible();
    expect(
      within(detail).getByRole("link", { name: "Open experiment" }),
    ).toHaveAttribute("href", "/evals/experiments/experiment-1/overview");
    expect(
      within(detail).getByRole("button", { name: "Copy experiment ID" }),
    ).toBeInTheDocument();
    expect(
      await within(detail).findByText(
        "2 cases × 2 variants × 2 repetitions = 8 expected members",
      ),
    ).toBeInTheDocument();
    const variants = within(detail).getByRole("region", { name: "Variants" });
    expect(within(variants).getByText("A · Baseline")).toBeInTheDocument();
    expect(within(variants).getByTitle("trace-a@1")).toBeInTheDocument();
    expect(within(variants).getByText("B · Candidate")).toBeInTheDocument();
    expect(within(variants).getByTitle("trace-b@1")).toBeInTheDocument();
    const coverage = within(detail).getByRole("region", {
      name: "Experiment coverage",
    });
    expect(within(coverage).getByText("Inconclusive")).toBeInTheDocument();
    const sections = within(detail).getByRole("navigation", {
      name: "Open an experiment section",
    });
    expect(
      within(sections)
        .getAllByRole("link")
        .map((link) => link.getAttribute("href")),
    ).toEqual([
      "/evals/experiments/experiment-1/overview",
      "/evals/experiments/experiment-1/comparison",
      "/evals/experiments/experiment-1/efficiency",
      "/evals/experiments/experiment-1/attempts",
      "/evals/experiments/experiment-1/setup",
    ]);
  });

  it("flags a row's conclusion when its comparison view is stale", async () => {
    const fixture = createEvalFixture({ prepared: true });
    fixture.state.experiment.freshness = "stale";
    start(fixture, "/evals");
    const row = (
      await screen.findByRole("link", { name: "Trace instructions" })
    ).closest("li")!;
    expect(within(row).getByText("Inconclusive")).toBeInTheDocument();
    expect(
      within(row).getByText(
        "Evidence changed · refresh to review the current result",
      ),
    ).toHaveAttribute("data-stale");
  });

  it("adds no freshness note to a current conclusion", async () => {
    const fixture = createEvalFixture({ prepared: true });
    fixture.state.experiment.freshness = "current";
    start(fixture, "/evals");
    const row = (
      await screen.findByRole("link", { name: "Trace instructions" })
    ).closest("li")!;
    expect(within(row).getByText("Inconclusive")).toBeInTheDocument();
    expect(within(row).queryByText("View is current")).not.toBeInTheDocument();
  });

  it("moves the selection with J and opens it with Enter", async () => {
    const fixture = createEvalFixture({ prepared: true });
    const user = userEvent.setup();
    const router = start(fixture, "/evals");
    const first = await screen.findByRole("link", {
      name: "Trace instructions",
    });
    expect(screen.getByRole("link", { name: "Findings" })).toHaveAttribute(
      "href",
      "/evals/findings",
    );
    expect(first.closest("[aria-keyshortcuts]")).toHaveAttribute(
      "aria-keyshortcuts",
      "J K ArrowDown ArrowUp Enter",
    );
    await user.keyboard("j");
    await waitFor(() =>
      expect(router.state.location.search).toBe("?experiment=experiment-1"),
    );
    await screen.findByRole("link", { name: "Open experiment" });
    const row = screen.getByRole("link", { name: "Trace instructions" });
    row.focus();
    await user.keyboard("{Enter}");
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/evals/experiments/experiment-1/overview",
      ),
    );
    await screen.findByRole("link", { name: "Manage workspace" });
    expect(screen.getByRole("link", { name: "Findings" })).toHaveAttribute(
      "href",
      "/evals/findings?evalId=experiment-1&managedOnly=true",
    );
  });

  it("steps back one page without losing the workspace or outcome", async () => {
    const user = userEvent.setup();
    const router = start(
      createEvalFixture(),
      "/evals?projectId=evaluation-1&outcome=finished&cursor=two&cursor=three",
    );
    expect(
      await screen.findByText(
        /Counts, search and outcomes cover this page only/,
      ),
    ).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Previous" }));
    await waitFor(() =>
      expect(router.state.location.search).toBe(
        "?projectId=evaluation-1&outcome=finished&cursor=two",
      ),
    );
    await user.click(screen.getByRole("button", { name: "First page" }));
    await waitFor(() =>
      expect(router.state.location.search).toBe(
        "?projectId=evaluation-1&outcome=finished",
      ),
    );
  });

  it("does not send the removed filters of an older link", async () => {
    const fixture = createEvalFixture();
    start(fixture, "/evals?state=ready&controlMode=external&datasetId=d");
    const list = await screen.findByRole("region", { name: "Experiments" });
    // The fixture answers 422 to a list request with an undeclared filter.
    expect(
      await within(list).findByRole("link", { name: "Trace instructions" }),
    ).toBeVisible();
  });

  it("continues a draft's setup and filters by workspace only", async () => {
    const fixture = createEvalFixture();
    const user = userEvent.setup();
    const router = start(fixture, "/evals?experiment=experiment-1");
    const detail = await screen.findByRole("region", { name: "Experiment" });
    expect(
      await within(detail).findByRole("link", { name: "Continue setup" }),
    ).toHaveAttribute("href", "/evals/experiments/experiment-1/setup");
    expect(
      within(preview()).getByText(
        "Configure the variants and cases, then prepare the experiment.",
      ),
    ).toBeInTheDocument();
    const nav = within(
      screen.getByRole("navigation", { name: "Evaluation collections" }),
    );
    expect(nav.getByRole("link", { name: "Leaderboard" })).toHaveAttribute(
      "href",
      "/evals/leaderboard?experiment=experiment-1",
    );
    const workspace = screen.getByLabelText("Evaluation workspace");
    expect(workspace).toBeVisible();
    expect(
      within(workspace)
        .getAllByRole("option")
        .map((option) => option.textContent),
    ).toEqual(["All workspaces", "Evaluation workspace"]);
    for (const removed of ["Lifecycle", "Control mode", "Dataset ID"])
      expect(screen.queryByLabelText(removed)).not.toBeInTheDocument();
    await user.selectOptions(workspace, "evaluation-1");
    await waitFor(() =>
      expect(router.state.location.search).toBe(
        "?experiment=experiment-1&projectId=evaluation-1",
      ),
    );
    expect(nav.getByRole("link", { name: "All experiments" })).toHaveAttribute(
      "href",
      "/evals?projectId=evaluation-1",
    );
    await user.selectOptions(workspace, "");
    await waitFor(() =>
      expect(router.state.location.search).toBe("?experiment=experiment-1"),
    );
  });
});
