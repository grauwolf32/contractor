import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { AuditProfile } from "../../../api/audits";
import { queryKeys } from "../../../api/query-keys";
import { deferred } from "../../../test/deferred";
import { CSRF_TOKEN } from "../../../test/render";
import { failure, gatewayFailure, json, page } from "../../../test/responses";
import {
  assertionProfileFixture,
  checklist,
  withExecutionParameters,
  draftAudit,
  materialFixture,
  nuclei,
  openapiYaml,
  profileFixture,
  projectFixture,
  sourceZip,
  startedAudit,
  startResponse,
  top10,
  trace,
  wstgLive,
} from "./test-fixtures";
import { chooseMaterial, renderStart } from "./test-support";

const START = "/checks/new?project=project_shop";

function list() {
  return screen.getByRole("region", { name: "Check types" });
}

function setup() {
  return screen.getByRole("region", { name: "Set up the check" });
}

/** Waits until the check types are grouped by readiness. */
async function waitForTypes() {
  const groups = await screen.findAllByRole("region", {
    name: /^(Ready with your materials|Needs more materials|No format match yet|Can't run on this server|All check types)$/,
  });
  return groups[0]!;
}

function startButton() {
  return screen.getByRole("button", { name: "Start check" });
}

async function bodyOf(request: Request | undefined): Promise<unknown> {
  if (request === undefined) throw new Error("request was not sent");
  return request.clone().json();
}

describe("Start a check: project", () => {
  it("asks for a project first and carries the other parameters over", async () => {
    const { user, router } = renderStart(
      "/checks/new?objective=Find+IDOR&type=source-review",
      {
        projects: [
          projectFixture(),
          projectFixture({ projectId: "project_other", name: "Other" }),
        ],
        profiles: [top10],
        materials: [sourceZip],
      },
    );
    const projects = await screen.findByRole("region", { name: "Projects" });
    expect(
      within(projects).getByRole("heading", {
        level: 1,
        name: "Start a check",
      }),
    ).toBeVisible();
    expect(screen.getByText("Choose a project")).toBeVisible();
    await user.click(
      await within(projects).findByRole("link", { name: "Shop service" }),
    );
    await waitFor(() =>
      expect(
        new URLSearchParams(router.state.location.search).get("project"),
      ).toBe("project_shop"),
    );
    const params = new URLSearchParams(router.state.location.search);
    expect(params.get("objective")).toBe("Find IDOR");
    expect(params.get("type")).toBe("source-review");
    expect(
      await screen.findByRole("heading", {
        level: 1,
        name: "Start a check",
      }),
    ).toBeVisible();
    expect(
      await screen.findByLabelText("Your objective, in your own words"),
    ).toHaveValue("Find IDOR");
  });

  it("returns to the picker when the project does not exist", async () => {
    renderStart("/checks/new?project=project_gone", {
      project: null,
      projects: [projectFixture()],
      profiles: [top10],
    });
    expect(await screen.findByText(/This project was not found/)).toBeVisible();
    expect(
      await screen.findByRole("link", { name: "Shop service" }),
    ).toHaveAttribute("href", "/checks/new?project=project_shop");
  });
});

describe("Start a check: check types", () => {
  const catalog: AuditProfile[] = [trace, top10, checklist, wstgLive];

  it("groups published common types by exact input readiness", async () => {
    const { user } = renderStart(START, {
      profiles: catalog,
      materials: [
        sourceZip,
        materialFixture("openapi-bundle", "application/zip"),
      ],
    });
    const ready = await screen.findByRole("region", {
      name: "Ready with your materials",
    });
    expect(
      within(ready).getByRole("link", { name: "API endpoint trace" }),
    ).toBeVisible();
    expect(
      within(ready).getByRole("link", { name: "Source review" }),
    ).toBeVisible();
    const needs = screen.getByRole("region", { name: "Needs more materials" });
    expect(
      within(needs).getByRole("link", { name: "Http observe" }),
    ).toBeVisible();
    expect(within(list()).queryByText(/Missing:|Add materials/)).toBeNull();
    await user.click(
      within(needs).getByRole("link", { name: "Selected materials" }),
    );
    expect(await within(setup()).findByText("Checklist")).toBeVisible();
    expect(
      within(setup()).getByRole("button", { name: "Add materials" }),
    ).toBeVisible();
    expect(
      screen.queryByRole("region", { name: "Can't run on this server" }),
    ).toBeNull();
  });

  it("keeps a large matching catalog grouped and counts each family once", async () => {
    const profiles = Array.from({ length: 10 }, (_, i) =>
      profileFixture(`notes-${i}`),
    );
    const { user } = renderStart(START, {
      profiles: [
        profileFixture("project-discovery"),
        ...profiles,
        profileFixture("notes-1", { version: "2" }),
        trace,
      ],
      materials: [sourceZip],
    });
    const ready = within(
      await screen.findByRole("region", { name: "Ready with your materials" }),
    );
    expect(
      ready.getByRole("heading", { name: "Ready with your materials 11" }),
    ).toBeVisible();
    expect(ready.getByRole("link", { name: "Project overview" })).toBeVisible();
    const source = ready.getByRole("button", { name: /Source code 10/ });
    expect(source).toHaveAttribute("aria-expanded", "false");
    await user.click(source);
    expect(ready.getAllByRole("link")).toHaveLength(11);
    const needs = within(
      screen.getByRole("region", { name: "Needs more materials" }),
    );
    expect(needs.getAllByRole("link")).toHaveLength(1);
    expect(
      needs.getByRole("link", { name: "API endpoint trace" }),
    ).toBeVisible();
  });

  it("searches declared outputs and uses only expanded rows for keyboard navigation", async () => {
    const report = assertionProfileFixture();
    const { user, router } = renderStart(START, {
      profiles: [trace, report, top10],
      materials: [],
    });
    await waitForTypes();
    const picker = within(list());
    const group = picker.getByRole("button", { name: /Checklists/ });
    await user.click(group);
    expect(group).toHaveAttribute("aria-expanded", "false");
    expect(
      picker.queryByRole("link", { name: "Custom source checklist" }),
    ).toBeNull();
    await user.keyboard("j");
    await waitFor(() =>
      expect(router.state.location.search).toContain("type=source-review"),
    );
    const search = picker.getByRole("searchbox");
    await user.type(search, "result checklist");
    expect(
      picker.getByRole("link", { name: "Custom source checklist" }),
    ).toBeVisible();
    expect(picker.queryByRole("link", { name: "Source review" })).toBeNull();
    await user.keyboard("{Enter}");
    expect(await within(setup()).findByText("Declared outputs")).toBeVisible();
    expect(within(setup()).getByText("Result")).toBeVisible();
    await user.clear(search);
    expect(
      picker.getByRole("link", { name: "Custom source checklist" }),
    ).toHaveAttribute("aria-current", "true");
  });

  it("treats a match beyond the first 200 materials as unknown until loaded", async () => {
    const pages: number[] = [];
    const { user } = renderStart(START, {
      profiles: [top10],
      materials: (_req, url) => {
        const index = Number(url.searchParams.get("cursor") ?? "0");
        pages.push(index);
        if (index === 4) return json(page([sourceZip]));
        return json({
          items: Array.from({ length: 50 }, (_, n) =>
            materialFixture(`notes-${index * 50 + n}`, "text/plain"),
          ),
          page: { hasMore: true, nextCursor: String(index + 1) },
        });
      },
    });
    const picker = within(list());
    expect(await picker.findByText("200 materials loaded")).toBeVisible();
    expect(pages).toEqual([0, 1, 2, 3]);
    expect(
      picker.getByRole("region", { name: "No format match yet" }),
    ).toBeVisible();
    expect(
      screen.queryByText(/Add source code .* to the project first/),
    ).toBeNull();
    expect(startButton()).toBeDisabled();
    await user.click(
      picker.getByRole("button", { name: "Load more materials" }),
    );
    expect(
      await picker.findByRole("region", { name: "Ready with your materials" }),
    ).toBeVisible();
    expect(pages).toEqual([0, 1, 2, 3, 4]);
    expect(within(setup()).getByText("shop-source-r1")).toBeVisible();
  });

  it("suggests a shipped common check type from the objective", async () => {
    renderStart(START + "&objective=Trace+the+API+endpoints", {
      profiles: [trace, top10],
      materials: [sourceZip, openapiYaml],
    });
    await waitForTypes();
    const row = within(list())
      .getByRole("link", { name: "API endpoint trace" })
      .closest("li")!;
    expect(within(row).getByText("Suggested")).toBeVisible();
    expect(
      within(setup()).getByRole("heading", { name: "API endpoint trace" }),
    ).toBeVisible();
  });

  it("follows the type parameter and says when it names nothing", async () => {
    renderStart(`${START}&type=missing-type`, {
      profiles: [trace, top10],
      materials: [sourceZip, openapiYaml],
    });
    await waitForTypes();
    expect(
      screen.getByText(/This server lists no check type named/),
    ).toBeVisible();
    const selected = within(list())
      .getAllByRole("link")
      .find((link) => link.getAttribute("aria-current") === "true");
    expect(selected).toHaveTextContent("API endpoint trace");
  });

  it("moves through check types with J and K", async () => {
    const { user, router } = renderStart(START, {
      profiles: [trace, top10, checklist],
      materials: [sourceZip, openapiYaml],
    });
    await waitForTypes();
    await user.keyboard("j");
    await waitFor(() =>
      expect(
        new URLSearchParams(router.state.location.search).get("type"),
      ).toBe("selected-materials"),
    );
    await user.keyboard("j");
    await waitFor(() =>
      expect(
        new URLSearchParams(router.state.location.search).get("type"),
      ).toBe("source-review"),
    );
    await user.keyboard("k");
    await waitFor(() =>
      expect(
        new URLSearchParams(router.state.location.search).get("type"),
      ).toBe("selected-materials"),
    );
  });

  it("keeps the check types and Start check when refreshing them fails", async () => {
    let unavailable = false;
    const { user } = renderStart(`${START}&type=source-review`, {
      projects: [projectFixture()],
      profiles: [top10],
      profileList: () =>
        unavailable ? gatewayFailure(503) : json(page([top10])),
      materials: [sourceZip],
    });
    await waitForTypes();
    unavailable = true;
    // Through the project picker and back: the list is read again.
    await user.click(
      within(list()).getByRole("link", { name: "Change project" }),
    );
    await user.click(await screen.findByRole("link", { name: "Shop service" }));
    expect(
      await screen.findByText(
        "Check types could not be refreshed. The list shows the ones read before.",
      ),
    ).toBeVisible();
    expect(
      within(list()).getByRole("link", { name: "Source review" }),
    ).toBeVisible();
    expect(startButton()).toBeEnabled();
    expect(screen.getByRole("button", { name: "Save as draft" })).toBeEnabled();
    unavailable = false;
    await user.click(within(list()).getByRole("button", { name: "Try again" }));
    await waitFor(() =>
      expect(screen.queryByText(/could not be refreshed/)).toBeNull(),
    );
  });

  it("looks for a named check type on pages not read yet", async () => {
    const { user } = renderStart(`${START}&type=selected-materials`, {
      profiles: [top10, checklist],
      profileList: (_request, url) =>
        url.searchParams.get("cursor") === null
          ? json(page([top10], "2"))
          : json(page([checklist])),
      materials: [sourceZip],
    });
    await waitForTypes();
    expect(
      screen.getByText(/is among those loaded so far\. Load more check types/),
    ).toBeVisible();
    await user.click(
      screen.getByRole("button", { name: "Load more check types" }),
    );
    expect(
      await within(setup()).findByRole("heading", {
        level: 2,
        name: "Selected materials",
      }),
    ).toBeVisible();
    expect(screen.queryByText(/is among those loaded so far/)).toBeNull();
  });

  it("keeps the check types when loading more of them fails", async () => {
    let unavailable = true;
    const { user } = renderStart(`${START}&type=source-review`, {
      profiles: [top10, checklist],
      profileList: (_request, url) =>
        url.searchParams.get("cursor") === null
          ? json(page([top10], "2"))
          : unavailable
            ? gatewayFailure(502)
            : json(page([checklist])),
      materials: [sourceZip],
    });
    await waitForTypes();
    await user.click(
      screen.getByRole("button", { name: "Load more check types" }),
    );
    expect(
      await screen.findByText("More check types could not be loaded."),
    ).toBeVisible();
    expect(
      within(list()).getByRole("link", { name: "Source review" }),
    ).toBeVisible();
    expect(startButton()).toBeEnabled();
    unavailable = false;
    await user.click(within(list()).getByRole("button", { name: "Try again" }));
    expect(
      await within(list()).findByRole("link", { name: "Selected materials" }),
    ).toBeVisible();
    expect(
      screen.queryByText("More check types could not be loaded."),
    ).toBeNull();
  });

  it("links to every check type in the Library", async () => {
    renderStart(START, { profiles: [top10], materials: [sourceZip] });
    await waitForTypes();
    expect(
      within(list()).getByRole("link", { name: "See all check types" }),
    ).toHaveAttribute("href", "/catalog/audit-presets");
  });

  it("keeps the typed objective and the chosen type when changing the project", async () => {
    const { user } = renderStart(`${START}&type=source-review`, {
      projects: [projectFixture()],
      profiles: [top10],
      materials: [sourceZip],
    });
    await waitForTypes();
    await user.type(
      screen.getByLabelText("Your objective, in your own words"),
      "Review sessions",
    );
    const change = within(list()).getByRole("link", { name: "Change project" });
    expect(change).toHaveAttribute(
      "href",
      "/checks/new?type=source-review&objective=Review+sessions",
    );
    await user.click(change);
    await user.click(await screen.findByRole("link", { name: "Shop service" }));
    expect(
      await screen.findByLabelText("Your objective, in your own words"),
    ).toHaveValue("Review sessions");
    expect(
      await within(setup()).findByRole("heading", {
        level: 2,
        name: "Source review",
      }),
    ).toBeVisible();
  });
});

describe("Start a check: materials", () => {
  it("attaches the only match and asks when several materials match", async () => {
    const second = materialFixture("shop-openapi-v2", "application/json");
    const { user } = renderStart(`${START}&type=openapi-operation-trace`, {
      profiles: [trace],
      materials: [sourceZip, openapiYaml, second],
    });
    await waitForTypes();
    const materials = within(setup()).getByRole("region", {
      name: "Materials",
    });
    const source = within(materials).getByText("Source code").closest("li")!;
    expect(source).toHaveTextContent("shop-source");
    expect(source).toHaveTextContent("shop-source-r1");
    expect(source).toHaveTextContent(
      "Attached: the only material in a matching format.",
    );
    // The API spec input also takes ZIP, so three materials match by format.
    expect(
      within(materials).getByRole("button", {
        name: "Choose API spec material",
      }),
    ).toBeVisible();
    expect(startButton()).toBeDisabled();
    expect(screen.getByText("Choose the API spec material.")).toBeVisible();
    await chooseMaterial(user, "API spec", second);
    expect(startButton()).toBeEnabled();
  });

  it("asks when one material is the only match of several inputs", async () => {
    const spec = materialFixture("openapi", "application/json");
    const { user } = renderStart(`${START}&type=openapi-nuclei-scan`, {
      profiles: [nuclei],
      materials: [spec],
    });
    await waitForTypes();
    expect(
      within(setup()).getByText(
        "Missing: Another material for API spec or request values",
      ),
    ).toBeVisible();
    const materials = within(setup()).getByRole("region", {
      name: "Materials",
    });
    expect(
      within(materials).getByRole("button", {
        name: "Choose API spec material",
      }),
    ).toBeVisible();
    expect(
      within(materials).getByRole("button", {
        name: "Choose request values material",
      }),
    ).toBeVisible();
    expect(startButton()).toBeDisabled();
    await chooseMaterial(user, "API spec", spec);
    await chooseMaterial(user, "Request values", spec);
    expect(
      within(materials).queryByText(/Missing: Another material/),
    ).toBeNull();
    expect(
      within(materials).getByText(
        /The same material is attached to API spec and request values\./,
      ),
    ).toBeVisible();
    expect(startButton()).toBeEnabled();
  });

  it("lets the user drop an optional material and keeps that choice", async () => {
    const notes = materialFixture("notes", "text/markdown");
    const profile = profileFixture("notes-review", {
      inputs: {
        source: { required: true, media_types: ["application/zip"] },
        notes: { required: false, media_types: ["text/markdown"] },
      },
    });
    const { user, sent } = renderStart(START, {
      profiles: [profile],
      materials: [sourceZip, notes],
    });
    await waitForTypes();
    await user.click(
      within(setup()).getByRole("button", { name: "Don't use Notes" }),
    );
    expect(
      within(setup()).queryByRole("button", { name: "Choose notes material" }),
    ).toBeNull();
    await user.click(
      within(setup()).getByRole("button", {
        name: /Show additional materials/,
      }),
    );
    expect(
      within(setup()).getByRole("button", { name: "Choose notes material" }),
    ).toBeVisible();
    await user.type(
      screen.getByLabelText("Your objective, in your own words"),
      "Review",
    );
    expect(
      within(setup()).getByRole("button", { name: "Choose notes material" }),
    ).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Save as draft" }));
    await waitFor(() => expect(sent("POST", "/audits")).toHaveLength(1));
    await expect(bodyOf(sent("POST", "/audits")[0])).resolves.toMatchObject({
      inputs: { source: sourceZip.artifact },
    });
  });

  it("reads a bounded number of pages and never treats a partial inventory as unique", async () => {
    let reads = 0;
    const { user } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: (_request, url) => {
        reads += 1;
        const index = Number(url.searchParams.get("cursor") ?? "0");
        return json({
          items: [
            materialFixture(
              `source-${index}`,
              index === 0 ? "application/zip" : "text/plain",
            ),
          ],
          page: { hasMore: index < 4, nextCursor: String(index + 1) },
        });
      },
    });
    await waitForTypes();
    const materials = within(setup()).getByRole("region", {
      name: "Materials",
    });
    expect(reads).toBe(4);
    expect(within(list()).getByText("4 materials loaded")).toBeVisible();
    expect(
      within(materials).getByRole("button", {
        name: "Choose source code material",
      }),
    ).toBeVisible();
    await user.click(
      within(list()).getByRole("button", { name: "Load more materials" }),
    );
    await waitFor(() => expect(reads).toBe(5));
    // Every page is read now, so the only ZIP is attached.
    expect(await within(materials).findByText("source-0-r1")).toBeVisible();
  });

  it("reads a failed further page of materials again on retry", async () => {
    const reads: string[] = [];
    let unavailable = true;
    const { user } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: (_request, url) => {
        const cursor = url.searchParams.get("cursor") ?? "0";
        reads.push(cursor);
        const index = Number(cursor);
        if (index === 4 && unavailable) return gatewayFailure(503);
        return json({
          items: [
            materialFixture(
              `source-${index}`,
              index === 0 ? "application/zip" : "text/plain",
            ),
          ],
          page: { hasMore: index < 4, nextCursor: String(index + 1) },
        });
      },
    });
    await waitForTypes();
    const materials = within(setup()).getByRole("region", {
      name: "Materials",
    });
    await user.click(
      within(list()).getByRole("button", { name: "Load more materials" }),
    );
    expect(
      await within(materials).findByText(
        "More of the project's materials could not be loaded.",
      ),
    ).toBeVisible();
    // A partial inventory still waits for a choice.
    expect(
      within(materials).getByRole("button", {
        name: "Choose source code material",
      }),
    ).toBeVisible();
    unavailable = false;
    await user.click(
      within(materials).getByRole("button", {
        name: "Retry loading materials",
      }),
    );
    expect(await within(materials).findByText("source-0-r1")).toBeVisible();
    // Only the failed page is read again.
    expect(reads).toEqual(["0", "1", "2", "3", "4", "4"]);
  });

  it("keeps attached materials when refreshing them fails", async () => {
    let unavailable = false;
    const { queryClient } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: () =>
        unavailable ? gatewayFailure(503) : json(page([sourceZip])),
    });
    await waitForTypes();
    const materials = within(setup()).getByRole("region", {
      name: "Materials",
    });
    expect(
      within(materials).getByText(
        "Attached: the only material in a matching format.",
      ),
    ).toBeVisible();
    unavailable = true;
    await act(async () => {
      await queryClient.refetchQueries({
        queryKey: queryKeys.projects.artifacts.picker("project_shop"),
      });
    });
    expect(
      await within(materials).findByText(
        "The project's materials could not be refreshed. The page uses the ones read before.",
      ),
    ).toBeVisible();
    expect(
      within(materials).getByText(
        "Attached: the only material in a matching format.",
      ),
    ).toBeVisible();
    expect(within(materials).queryByRole("combobox")).toBeNull();
    expect(startButton()).toBeEnabled();
  });
});

describe("Start a check: options and starting", () => {
  it("sends advanced options in the create request, then starts the check", async () => {
    const newer = { ...top10, ref: { ...top10.ref, version: "2" } };
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10, newer],
      materials: [sourceZip],
    });
    await waitForTypes();
    await user.type(
      screen.getByLabelText("Your objective, in your own words"),
      "Review session handling",
    );
    await user.click(screen.getByText("Advanced options"));
    const versionSelect = screen.getByLabelText("Check type version");
    expect(versionSelect).toHaveValue("2");
    await user.selectOptions(versionSelect, "1");
    expect(await screen.findByText("source-review@1")).toBeVisible();

    await user.type(screen.getByLabelText("Target"), "checkout service");
    await user.type(
      screen.getByLabelText("Authorization scope"),
      "Staging only",
    );
    await user.click(screen.getByText("Technical details", { exact: true }));
    await user.type(
      screen.getByLabelText("Runtime configuration labels"),
      "debug, caido",
    );
    await user.click(screen.getByRole("button", { name: "+ cloud" }));
    await user.type(screen.getByLabelText("Label value 1"), "aws");
    await user.click(screen.getByRole("button", { name: "+ Add label" }));
    await user.type(screen.getByLabelText("Label key 2"), "team");
    await user.type(screen.getByLabelText("Label value 2"), "appsec");
    await user.click(startButton());

    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    const [create] = sent("POST", "/projects/project_shop/audits");
    expect(create?.headers.get("Idempotency-Key")).toMatch(/^create-audit-ui-/);
    expect(create?.headers.get("X-CSRF-Token")).toBe(CSRF_TOKEN);
    await expect(bodyOf(create)).resolves.toEqual({
      expectedModelSelectionDigest: "sha256:" + "a".repeat(64),
      profile: { name: "source-review", version: "1" },
      inputs: { source: sourceZip.artifact },
      runtimeLabels: ["debug", "caido"],
      labels: { cloud: "aws", team: "appsec" },
      scope: {
        objective: "Review session handling",
        target: "checkout service",
        authorizationScope: "Staging only",
      },
    });
    const [start] = sent("POST", "/v1/audits/audit_new/start");
    expect(start?.headers.get("If-Match")).toBe('"1"');
    expect(start?.headers.get("Idempotency-Key")).toMatch(/^start-audit-ui-/);
    expect(start?.headers.get("X-CSRF-Token")).toBe(CSRF_TOKEN);
    await expect(bodyOf(start)).resolves.toEqual({ deadlineSeconds: 86400 });
  });

  it.each([
    ["24 hours", undefined, 86400],
    ["7 days", undefined, 604800],
    ["No time limit", undefined, 0],
    ["Custom", "1.5", 5400],
  ] as const)(
    "starts with the time limit %s",
    async (choice, hours, seconds) => {
      const { user, sent } = renderStart(`${START}&type=source-review`, {
        profiles: [top10],
        materials: [sourceZip],
      });
      await waitForTypes();
      const select = screen.getByLabelText("Time limit");
      expect(select).toHaveValue("86400");
      await user.selectOptions(select, choice);
      if (hours !== undefined) {
        const field = screen.getByLabelText("Time limit in hours");
        await user.clear(field);
        await user.type(field, hours);
      }
      await user.click(startButton());
      await waitFor(() => expect(sent("POST", "/start")).toHaveLength(1));
      await expect(bodyOf(sent("POST", "/start")[0])).resolves.toEqual({
        deadlineSeconds: seconds,
      });
    },
  );

  it("leaves the user where they went when the start answers after they left", async () => {
    const startAnswered = deferred();
    const runsCode = deferred();
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      start: async (_request, url) => {
        await startAnswered.promise;
        const auditId = decodeURIComponent(url.pathname.split("/")[3] ?? "");
        const started = startResponse(draftAudit(top10, { auditId }));
        return json(started, 200, { ETag: `"${started.audit.revision}"` });
      },
      slowPage: { path: "/runs", until: runsCode.promise },
    });
    await waitForTypes();
    await user.click(startButton());
    await waitFor(() => expect(sent("POST", "/start")).toHaveLength(1));

    // The user goes to Runs while the start is on its way; Runs' code is
    // still loading, so the start page stays on screen meanwhile.
    act(() => {
      void router.navigate("/runs");
    });
    await waitFor(() =>
      expect(router.state.navigation.location?.pathname).toBe("/runs"),
    );
    await act(async () => {
      startAnswered.resolve();
      await startAnswered.promise;
      await new Promise((resolve) => window.setTimeout(resolve, 50));
    });
    expect(router.state.navigation.location?.pathname).toBe("/runs");

    runsCode.resolve();
    expect(await screen.findByText("The slow page")).toBeVisible();
    expect(router.state.location.pathname).toBe("/runs");
  });

  it("refuses a custom time limit outside 0.01 to 8760 hours", async () => {
    const { user } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
    });
    await waitForTypes();
    await user.selectOptions(screen.getByLabelText("Time limit"), "Custom");
    const field = screen.getByLabelText("Time limit in hours");
    await user.clear(field);
    await user.type(field, "9000");
    expect(
      screen.getByText(
        "Enter a time limit from 0.01 to 8760 hours (365 days).",
      ),
    ).toHaveAttribute("role", "alert");
    expect(field).toHaveAttribute("aria-invalid", "true");
    expect(startButton()).toBeDisabled();
    // A draft does not need a time limit.
    expect(screen.getByRole("button", { name: "Save as draft" })).toBeEnabled();
  });

  it("saves a draft without starting it", async () => {
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
    });
    await waitForTypes();
    await user.click(screen.getByRole("button", { name: "Save as draft" }));
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    expect(sent("POST", "/projects/project_shop/audits")).toHaveLength(1);
    expect(sent("POST", "/start")).toHaveLength(0);
  });

  it("starts from the objective with Ctrl+Enter", async () => {
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
    });
    await waitForTypes();
    expect(startButton()).toHaveAttribute(
      "aria-keyshortcuts",
      "Control+Enter Meta+Enter",
    );
    await user.type(
      screen.getByLabelText("Your objective, in your own words"),
      "Quick risk review",
    );
    await user.keyboard("{Control>}{Enter}{/Control}");
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    expect(sent("POST", "/start")).toHaveLength(1);
  });

  it("starts with Ctrl+Enter from the other fields, not from a link", async () => {
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
    });
    await waitForTypes();
    // On a link the key belongs to the link: the page leaves the event
    // alone, so Ctrl/⌘+Enter opens the link in a new tab.
    const link = within(list()).getByRole("link", { name: "Change project" });
    link.focus();
    expect(fireEvent.keyDown(link, { key: "Enter", ctrlKey: true })).toBe(true);
    expect(fireEvent.keyDown(link, { key: "Enter", metaKey: true })).toBe(true);
    await user.keyboard("{Control>}{Enter}{/Control}");
    expect(sent("POST", "/audits")).toHaveLength(0);
    await user.click(screen.getByText("Advanced options"));
    await user.click(screen.getByText("Technical details", { exact: true }));
    await user.type(
      screen.getByLabelText("Runtime configuration labels"),
      "debug",
    );
    await user.keyboard("{Control>}{Enter}{/Control}");
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    await expect(bodyOf(sent("POST", "/audits")[0])).resolves.toMatchObject({
      runtimeLabels: ["debug"],
    });
    expect(sent("POST", "/start")).toHaveLength(1);
  });
});

describe("Start a check: lost and refused answers", () => {
  it("retries a lost create request with the same key, then starts", async () => {
    let creates = 0;
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      create: () => {
        creates += 1;
        if (creates === 1) return Promise.reject(new TypeError("offline"));
        return json(draftAudit(top10), 201, { ETag: '"1"' });
      },
    });
    await waitForTypes();
    await user.click(startButton());
    expect(
      await screen.findByText("The check may already exist."),
    ).toBeVisible();
    expect(sent("POST", "/start")).toHaveLength(0);
    await user.click(
      screen.getByRole("button", { name: "Retry same request" }),
    );
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    const keys = sent("POST", "/projects/project_shop/audits").map((request) =>
      request.headers.get("Idempotency-Key"),
    );
    expect(keys).toHaveLength(2);
    expect(keys[1]).toBe(keys[0]);
    expect(sent("POST", "/start")).toHaveLength(1);
  });

  it("warns that a changed form after a lost answer uses a new key", async () => {
    const { user, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      create: () => Promise.reject(new TypeError("offline")),
    });
    await waitForTypes();
    await user.click(screen.getByRole("button", { name: "Save as draft" }));
    await screen.findByText("The check may already exist.");
    await user.type(
      screen.getByLabelText("Your objective, in your own words"),
      "Changed",
    );
    expect(
      screen.getByText(/The form changed after the answer was lost/),
    ).toBeVisible();
    expect(
      screen.queryByRole("button", { name: "Retry same request" }),
    ).toBeNull();
    await user.click(screen.getByRole("button", { name: "Save as draft" }));
    await waitFor(() => expect(sent("POST", "/audits")).toHaveLength(2));
    const [first, second] = sent("POST", "/audits").map((request) =>
      request.headers.get("Idempotency-Key"),
    );
    expect(second).not.toBe(first);
  });

  it("retries a lost start with the same key and never creates twice", async () => {
    let starts = 0;
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      start: () => {
        starts += 1;
        if (starts === 1) return Promise.reject(new TypeError("offline"));
        return json(startResponse(draftAudit(top10)), 200, { ETag: '"2"' });
      },
    });
    await waitForTypes();
    await user.click(startButton());
    expect(
      await screen.findByText("The check may already have started."),
    ).toBeVisible();
    expect(
      screen.getByRole("link", { name: "Open the check" }),
    ).toHaveAttribute("href", "/projects/project_shop/audits/audit_new");
    await user.click(
      screen.getByRole("button", { name: "Retry same request" }),
    );
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    expect(sent("POST", "/projects/project_shop/audits")).toHaveLength(1);
    const starts_ = sent("POST", "/start");
    expect(starts_).toHaveLength(2);
    expect(starts_[1]?.headers.get("Idempotency-Key")).toBe(
      starts_[0]?.headers.get("Idempotency-Key"),
    );
    expect(starts_[1]?.headers.get("If-Match")).toBe('"1"');
  });

  it("keeps the draft when the server refuses the start and starts it again", async () => {
    let starts = 0;
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      start: () => {
        starts += 1;
        return starts === 1
          ? failure(422, "audit_package_invalid", "The source archive is empty")
          : json(startResponse(draftAudit(top10)), 200, { ETag: '"2"' });
      },
    });
    await waitForTypes();
    await user.click(startButton());
    expect(
      await screen.findByText(
        "The check was saved as a draft but did not start.",
      ),
    ).toBeVisible();
    expect(screen.getByText("The source archive is empty")).toBeVisible();
    // Said only after a fresh read showed the draft.
    expect(sent("GET", "/v1/audits/audit_new")).toHaveLength(1);
    expect(
      screen.getByRole("link", { name: "Open the draft" }),
    ).toHaveAttribute("href", "/projects/project_shop/audits/audit_new");
    expect(
      screen.getByText(/Start check tries this draft again\./),
    ).toBeVisible();
    await user.click(startButton());
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    expect(sent("POST", "/projects/project_shop/audits")).toHaveLength(1);
    expect(sent("POST", "/start")).toHaveLength(2);
  });

  it("reads the check again after a refused start and stops when it already runs", async () => {
    // The first start reached the server, but its answer was lost.
    let starts = 0;
    let running = false;
    const { user, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      start: () => {
        starts += 1;
        if (starts === 1) {
          running = true;
          return Promise.reject(new TypeError("offline"));
        }
        return failure(412, "precondition_failed", "Audit revision changed");
      },
      audit: () => {
        const draft = draftAudit(top10);
        const audit = running ? startedAudit(draft) : draft;
        return json(audit, 200, { ETag: `"${audit.revision}"` });
      },
    });
    await waitForTypes();
    await user.click(startButton());
    await screen.findByText("The check may already have started.");
    // A new time limit is a new start request (new key, same revision).
    await user.selectOptions(screen.getByLabelText("Time limit"), "7 days");
    await user.click(startButton());
    expect(
      await screen.findByText("This check has already started."),
    ).toBeVisible();
    expect(screen.getByText(/The server shows it as Running\./)).toBeVisible();
    expect(
      screen.getByRole("link", { name: "Open the check" }),
    ).toHaveAttribute("href", "/projects/project_shop/audits/audit_new");
    expect(screen.queryByText(/did not start/)).toBeNull();
    expect(startButton()).toBeDisabled();
    expect(
      screen.getByRole("button", { name: "Save as draft" }),
    ).toBeDisabled();
    await user.keyboard("{Control>}{Enter}{/Control}");

    const startRequests = sent("POST", "/start");
    expect(startRequests).toHaveLength(2);
    expect(
      startRequests.map((request) => request.headers.get("If-Match")),
    ).toEqual(['"1"', '"1"']);
    expect(startRequests[1]?.headers.get("Idempotency-Key")).not.toBe(
      startRequests[0]?.headers.get("Idempotency-Key"),
    );
    await expect(bodyOf(startRequests[1])).resolves.toEqual({
      deadlineSeconds: 604800,
    });
    expect(sent("GET", "/v1/audits/audit_new")).toHaveLength(1);
    expect(sent("POST", "/projects/project_shop/audits")).toHaveLength(1);
  });

  it("starts the newer revision after the draft changed on the server", async () => {
    let starts = 0;
    const changed = draftAudit(top10, { revision: 3 });
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      start: () => {
        starts += 1;
        return starts === 1
          ? failure(412, "precondition_failed", "Audit revision changed")
          : json(startResponse(changed), 200, { ETag: '"4"' });
      },
      audit: () => json(changed, 200, { ETag: '"3"' }),
    });
    await waitForTypes();
    await user.click(startButton());
    expect(
      await screen.findByText(
        "The check was saved as a draft but did not start.",
      ),
    ).toBeVisible();
    expect(
      screen.getByText(
        /The check changed on the server after this page read it\. The page has read it again; review it before you start it again\./,
      ),
    ).toBeVisible();
    await user.click(startButton());
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    expect(
      sent("POST", "/start").map((request) => request.headers.get("If-Match")),
    ).toEqual(['"1"', '"3"']);
  });

  it("does not say a check did not start after a gateway failure", async () => {
    let starts = 0;
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      start: () => {
        starts += 1;
        return starts === 1
          ? gatewayFailure(504)
          : json(startResponse(draftAudit(top10)), 200, { ETag: '"2"' });
      },
    });
    await waitForTypes();
    await user.click(startButton());
    expect(
      await screen.findByText("The check may already have started."),
    ).toBeVisible();
    expect(screen.getByText("The start request failed.")).toBeVisible();
    expect(
      screen.getByText(/The server still shows it as a draft/),
    ).toBeVisible();
    expect(screen.queryByText(/did not start/)).toBeNull();
    expect(sent("GET", "/v1/audits/audit_new")).toHaveLength(1);
    await user.click(
      screen.getByRole("button", { name: "Retry same request" }),
    );
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    const startRequests = sent("POST", "/start");
    expect(startRequests).toHaveLength(2);
    expect(startRequests[1]?.headers.get("Idempotency-Key")).toBe(
      startRequests[0]?.headers.get("Idempotency-Key"),
    );
    expect(startRequests[1]?.headers.get("If-Match")).toBe('"1"');
  });

  it("holds Start check after a lost start answer and a changed form", async () => {
    let starts = 0;
    const { user, router, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      start: () => {
        starts += 1;
        if (starts === 1) return Promise.reject(new TypeError("offline"));
        return json(startResponse(draftAudit(top10)), 200, { ETag: '"2"' });
      },
    });
    await waitForTypes();
    await user.click(startButton());
    await screen.findByText("The check may already have started.");
    expect(screen.getByText(/it cannot start the check twice/)).toBeVisible();
    await user.type(
      screen.getByLabelText("Your objective, in your own words"),
      "Changed",
    );
    expect(
      screen.getByText(
        /The form changed since, so Start check would create and start a second check while the first one may be running\./,
      ),
    ).toBeVisible();
    expect(startButton()).toBeDisabled();
    expect(
      screen.getByText(
        "The first check may already be running. Retry the first request or open the check before you start another one.",
      ),
    ).toBeVisible();
    await user.keyboard("{Control>}{Enter}{/Control}");
    expect(sent("POST", "/projects/project_shop/audits")).toHaveLength(1);
    expect(sent("POST", "/start")).toHaveLength(1);
    // The first request, unchanged, settles it.
    await user.click(
      screen.getByRole("button", { name: "Retry same request" }),
    );
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(
        "/projects/project_shop/audits/audit_new",
      ),
    );
    expect(sent("POST", "/projects/project_shop/audits")).toHaveLength(1);
    const startRequests = sent("POST", "/start");
    expect(startRequests).toHaveLength(2);
    expect(startRequests[1]?.headers.get("Idempotency-Key")).toBe(
      startRequests[0]?.headers.get("Idempotency-Key"),
    );
  });

  it("shows a refused create with the server's message", async () => {
    const { user, sent } = renderStart(`${START}&type=source-review`, {
      profiles: [top10],
      materials: [sourceZip],
      create: () => failure(409, "conflict", "The project changed"),
    });
    await waitForTypes();
    await user.click(startButton());
    expect(await screen.findByText("The check was not created.")).toBeVisible();
    expect(screen.getByText("The project changed")).toBeVisible();
    expect(sent("POST", "/start")).toHaveLength(0);
  });
});

describe("exact launch context", () => {
  const latest = {
    ...sourceZip,
    artifact: { ...sourceZip.artifact, revision: "shop-v2" },
  };
  const old = { ...sourceZip, current: false };
  const profile = withExecutionParameters(profileFixture("document-summary"), {
    language: { required: true },
  });
  const original = draftAudit(profile, {
    auditId: "audit_original",
    state: "completed",
    scope: { objective: "Summarize docs" },
    parameters: { language: "English" },
    labels: { team: "docs" },
    runtimeLabels: ["local"],
    inputs: { source: { ref: old.artifact, digest: profile.ref.digest } },
  });
  const repeat = {
    profiles: [profileFixture(profile.ref.name, { version: "2" })],
    details: { "document-summary@1": profile },
    materials: [latest],
    audit: () => json(original, 200, { ETag: '"1"' }),
    metadata: () => json(old),
  };
  it("uses the material link even with 100 other matches and a newer revision", async () => {
    const { user, sent } = renderStart(
      `${START}&material=shop-source&namespace=sources&revision=shop-source-r1`,
      {
        profiles: [top10],
        materials: [
          latest,
          ...Array.from({ length: 100 }, (_, i) =>
            materialFixture("book-" + i, "application/zip"),
          ),
        ],
        metadata: () => json(old),
      },
    );
    await waitForTypes();
    await user.click(screen.getByRole("button", { name: "Save as draft" }));
    await waitFor(() => expect(sent("POST", "/audits")).toHaveLength(1));
    expect(await bodyOf(sent("POST", "/audits")[0])).toMatchObject({
      inputs: { source: old.artifact },
    });
  });
  it("opens the pinned version, changes one revision explicitly and submits only the edited draft", async () => {
    const { user, sent } = renderStart(
      START + "&repeat=audit_original",
      repeat,
    );
    await user.click(
      await screen.findByRole("button", { name: "Use latest · shop-v2" }),
    );
    expect(
      screen.getByRole("button", { name: "Use original revision" }),
    ).toBeVisible();
    expect(sent("POST", "/audits")).toHaveLength(0);
    const objective = screen.getByLabelText(
      "Your objective, in your own words",
    );
    expect(objective).toHaveValue("Summarize docs");
    await user.type(objective, " again");
    await user.click(screen.getByRole("button", { name: "Save as draft" }));
    await waitFor(() => expect(sent("POST", "/audits")).toHaveLength(1));
    expect(await bodyOf(sent("POST", "/audits")[0])).toEqual({
      expectedModelSelectionDigest: "sha256:" + "a".repeat(64),
      profile: { name: "document-summary", version: "1" },
      inputs: { source: latest.artifact },
      scope: { objective: "Summarize docs again" },
      parameters: { language: "English" },
      labels: { team: "docs" },
      runtimeLabels: ["local"],
    });
    expect(sent("POST", "/start")).toHaveLength(0);
  });
  it("blocks unavailable history until explicitly replaced", async () => {
    const { user } = renderStart(START + "&repeat=audit_original", {
      ...repeat,
      metadata: () => failure(404, "not_found"),
    });
    expect(
      await screen.findByText("Original revision unavailable."),
    ).toBeVisible();
    expect(startButton()).toBeDisabled();
    await user.click(
      screen.getByRole("button", { name: "Use latest · shop-v2" }),
    );
    expect(startButton()).toBeEnabled();
  });
  it("rejects a check from another project before resolving its inputs", async () => {
    const { requests } = renderStart(START + "&repeat=audit_original", {
      ...repeat,
      audit: () =>
        json({ ...original, projectId: "project_other" }, 200, { ETag: '"1"' }),
    });
    expect(await screen.findByText(/cannot be repeated/)).toBeVisible();
    expect(requests.some((r) => r.url.includes("/metadata"))).toBe(false);
  });
});
