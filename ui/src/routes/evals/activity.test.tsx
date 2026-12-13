import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it } from "vitest";
import { renderApplication } from "../../test/application";
import {
  finding,
  findingSource,
  findingSummary,
  project,
} from "../../test/builders";
import { json, page } from "../../test/responses";
import { stubEvalBrowser } from "./test-support";

beforeEach(stubEvalBrowser);

it("pages retained observations separately from the Inbox and opens the selected receipt", async () => {
  const user = userEvent.setup();
  const item = finding(
    "project-eval",
    "finding-one",
    {},
    { title: "Shared issue" },
  );
  const observed = findingSource(
    item,
    { receiptId: "second-receipt" },
    { title: "Second observation" },
  );
  const requests: URLSearchParams[] = [];
  const { router } = renderApplication(
    "/evals/findings?managedOnly=true&evalId=trial",
    {
      server: {
        "GET /v1/findings": ({ url }) => {
          const q = url.searchParams;
          if (q.get("scope") !== "eval") return json(page([]));
          requests.push(q);
          if (!q.has("cursor")) return json(page([], "next"));
          return json(
            page([
              {
                ...findingSummary(item),
                evaluation: {
                  receiptId: observed.receiptId,
                  observedAt: observed.createdAt,
                  managed: true,
                  evalId: "trial",
                  variant: "candidate",
                  caseId: "case-1",
                  sample: "2",
                },
              },
            ]),
          );
        },
        "GET /v1/projects/{projectId}/finding-sources/{receiptId}": ({
          params,
        }) => {
          expect(params.receiptId).toBe("second-receipt");
          return json(observed);
        },
      },
    },
  );
  expect(await screen.findByText("No matches on this page")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Next page" }));
  expect(
    await screen.findByRole("link", { name: "Shared issue" }),
  ).toHaveAttribute("href", "/issues/project-eval/finding-one");
  expect(screen.getByText("candidate")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "View observation" }));
  expect(await screen.findByText("Second observation")).toBeVisible();
  await user.type(screen.getByLabelText("Variant"), "candidate");
  await user.type(screen.getByLabelText("Case"), "case-1");
  await user.type(screen.getByLabelText("Sample"), "2");
  await user.click(screen.getByRole("button", { name: "Apply" }));
  expect(await screen.findByText("No matches on this page")).toBeVisible();
  expect(Object.fromEntries(requests.at(-1)!)).toMatchObject({
    scope: "eval",
    managedOnly: "true",
    evalId: "trial",
    variant: "candidate",
    caseId: "case-1",
    sample: "2",
  });
  expect(router.state.location.search).not.toContain("cursor");
  await user.click(screen.getByRole("link", { name: "Clear" }));
  expect(router.state.location.search).toBe("");
});

it("links to evaluation activity without adding that work to ordinary discovery", async () => {
  const user = userEvent.setup();
  const seen = new Set<string>();
  const { router } = renderApplication("/evals/findings", {
    server: {
      "GET /v1/projects": ({ url }) => {
        if (url.searchParams.get("scope") !== "eval") return json(page([]));
        seen.add("Projects");
        return json(page([project("evaluation-project")]));
      },
      "GET /v1/runs": ({ url }) => {
        if (url.searchParams.get("scope") === "eval") seen.add("Runs");
        return json(page([]));
      },
      "GET /v1/audits": ({ url }) => {
        if (url.searchParams.get("scope") === "eval") seen.add("Checks");
        return json(page([]));
      },
    },
  });
  for (const name of ["Projects", "Runs", "Checks"]) {
    const nav = await screen.findByRole("navigation", {
      name: "Evaluation activity",
    });
    await user.click(within(nav).getByRole("link", { name }));
    if (name === "Projects")
      expect(
        await screen.findByRole("link", { name: "evaluation-project" }),
      ).toHaveAttribute("href", "/projects/evaluation-project");
    else await screen.findByText("No matching " + name.toLowerCase());
    expect(router.state.location.pathname).toBe("/evals/" + name.toLowerCase());
    expect(seen.has(name)).toBe(true);
  }
});
