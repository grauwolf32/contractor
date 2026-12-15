import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { ArtifactMetadata } from "../../api/artifacts";
import {
  HTTP_EXCHANGE_MEDIA_TYPE,
  ARTIFACT_PAGE_SIZE,
  ENGAGEMENT_MEDIA_TYPE,
} from "../../api/artifacts";
import engagement from "../../test/fixtures/engagement-preview.json";
import {
  artifactMetadata,
  artifactWrite,
  conforming,
} from "../../test/builders";
import { fakeServer, type Routes } from "../../test/fake-server";
import { bytes, failure, json, page } from "../../test/responses";
import { renderWithAPI } from "../../test/render";
import { ProjectArtifactDetailRoute } from "../projects/artifact-detail";
import { ProjectArtifactRegion } from "../projects/artifact-region";

const PROJECT = "project-1";
const LIST = `/v1/projects/${PROJECT}/artifacts`;
const COMMIT = "a".repeat(40);
const LIST_READ = "GET /v1/projects/{projectId}/artifacts";
const WRITE = "PUT /v1/projects/{projectId}/artifacts/{namespace}/{name}";
const METADATA =
  "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}/metadata";
const GIT_IMPORT =
  "POST /v1/projects/{projectId}/artifacts/{namespace}/{name}/git-import";

const gitSource = {
  repositoryUrl: "https://example.test:443/repo.git",
  requestedRef: "main",
  resolvedCommit: COMMIT,
  importedAt: "2026-10-01T10:00:00Z",
};

function material(
  namespace: string,
  name: string,
  mediaType: string,
  extra: Partial<ArtifactMetadata> = {},
): ArtifactMetadata {
  return artifactMetadata(namespace, name, {
    artifact: { namespace, name, revision: `${name}-r1` },
    mediaType,
    size: 2048,
    createdAt: "2026-10-01T10:00:00Z",
    ...extra,
  });
}

function gitImported(metadata: ArtifactMetadata) {
  return conforming("GitImportResult", {
    artifact: metadata.artifact,
    mediaType: "application/zip",
    size: metadata.size,
    gitSource,
  });
}

function renderRegion(routes: Routes, path = `/projects/${PROJECT}/artifacts`) {
  return renderWithAPI(null, {
    path,
    server: fakeServer(routes),
    routes: [
      {
        path: "/projects/:projectId/artifacts",
        element: <ProjectArtifactRegion projectId={PROJECT} />,
      },
      {
        path: "/projects/:projectId/artifacts/:namespace/:name",
        element: <ProjectArtifactDetailRoute />,
      },
    ],
  });
}

function listOf(items: ArtifactMetadata[]) {
  return json(page(items));
}

describe("Project materials", () => {
  it("surfaces populated categories, keeps loaded counts and orders each group without new reads", async () => {
    const { user, router, requests } = renderRegion({
      [LIST_READ]: () =>
        listOf([
          material("docs", "atlas", "text/markdown", {
            createdAt: "2026-04-10T00:00:00Z",
            size: 500,
          }),
          material("docs", "zebra", "text/markdown", {
            createdAt: "2026-04-11T00:00:00Z",
            size: 200,
          }),
          material("artifacts", "store", "text/plain"),
        ]),
    });
    await screen.findByRole("link", { name: "docs/atlas" });
    const controls = within(
      screen.getByRole("group", { name: "Material category" }),
    );
    const categories = controls.getAllByRole("button");
    expect(categories).toHaveLength(3);
    expect(categories[0]).toHaveAccessibleName("All 3");
    expect(categories[1]).toHaveAccessibleName("Docs 2");
    expect(categories[2]).toHaveAccessibleName("Other 1");
    const docs = within(screen.getByRole("region", { name: "Docs" }));
    const names = () =>
      within(docs.getByRole("list"))
        .getAllByRole("link")
        .map((x) => x.textContent);
    expect(names()).toEqual(["zebra", "atlas"]);
    const n = requests.length;
    await user.selectOptions(screen.getByLabelText("Sort materials"), "size");
    expect(names()).toEqual(["atlas", "zebra"]);
    expect(router.state.location.search).toContain("materialsSort=size");
    await user.click(controls.getByRole("button", { name: /Other/ }));
    expect(screen.queryByRole("link", { name: "docs/atlas" })).toBeNull();
    expect(requests).toHaveLength(n);
  });
  it("folds typed exchanges without inspecting their content and counts only the current page", async () => {
    const files = Array.from({ length: ARTIFACT_PAGE_SIZE - 1 }, (_, i) =>
      material("records", `record-${i}`, HTTP_EXCHANGE_MEDIA_TYPE),
    );
    const { user, router, requests } = renderRegion({
      [LIST_READ]: () =>
        json(
          page(
            [...files, material("records", "generic", "application/json")],
            "more",
          ),
        ),
    });
    const http = within(
      await screen.findByRole("region", { name: "HTTP exchanges" }),
    );
    const filters = within(
      screen.getByRole("group", { name: "Material category" }),
    );
    expect(filters.getByRole("button", { name: "All 50" })).toBeVisible();
    expect(filters.getByRole("button", { name: "Other 1" })).toBeVisible();
    expect(http.getByText("on this page")).toBeVisible();
    const toggle = http.getByRole("button", { name: "HTTP exchanges" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(http.queryByRole("listitem")).toBeNull();
    await user.click(toggle);
    expect(http.getAllByRole("listitem")).toHaveLength(49);
    await user.click(toggle);
    await user.click(filters.getByRole("button", { name: "HTTP 49" }));
    expect(router.state.location.search).toContain("materialsKind=http");
    expect(http.getAllByRole("listitem")).toHaveLength(49);
    expect(screen.queryByRole("region", { name: "Other" })).toBeNull();
    await user.type(screen.getByRole("searchbox"), "record-42");
    expect(filters.getByRole("button", { name: "All 1" })).toBeVisible();
    expect(filters.getByRole("button", { name: "HTTP 1" })).toBeVisible();
    expect(
      http.getByRole("link", { name: "records/record-42" }),
    ).toHaveAttribute(
      "href",
      "/projects/project-1/artifacts/records/record-42?revision=record-42-r1",
    );
    expect(http.queryByText("View group")).toBeNull();
    expect(
      requests
        .map((r) => new URL(r.url).pathname)
        .filter((path) => path.startsWith(LIST)),
    ).toEqual([LIST]);
  });

  it("steps through filtered exact revisions even if a member is unavailable", async () => {
    const path =
      "/projects/project-1/artifacts?materialsSort=name&materialsSearch=note";
    const files = ["note-10", "unrelated", "note-2", "note-1"].map((name) =>
      material("docs", name, "text/plain", { size: 4 }),
    );
    const { user, router, requests } = renderRegion(
      {
        [LIST_READ]: () => json(page(files, "more")),
        [METADATA]: ({ params }) =>
          params.name === "note-2"
            ? failure(404)
            : json(files.find((item) => item.artifact.name === params.name)!),
        "GET /v1/projects/{projectId}/artifacts/{namespace}/{name}": () =>
          bytes("demo", "text/plain"),
      },
      path,
    );
    const groupLink = await screen.findByRole("link", {
      name: "View group: Docs",
    });
    expect(groupLink).toHaveAttribute(
      "href",
      "/projects/project-1/artifacts/docs/note-1?revision=note-1-r1",
    );
    await user.click(groupLink);
    const nav = () =>
      within(screen.getByRole("navigation", { name: "Material group" }));
    expect(nav().getByText("1 of 3 on page")).toBeVisible();
    expect(
      nav().getByRole("button", { name: "Previous material" }),
    ).toBeDisabled();
    await waitFor(() =>
      expect(
        requests.some((r) => new URL(r.url).pathname.endsWith("/docs/note-1")),
      ).toBe(true),
    );
    expect(requests.some((r) => /note-(2|10)|unrelated/.test(r.url))).toBe(
      false,
    );
    await user.click(nav().getByRole("button", { name: "Next material" }));
    expect(
      await screen.findByText(/Could not load this material/i),
    ).toBeVisible();
    expect(nav().getByText("2 of 3 on page")).toBeVisible();
    await user.click(nav().getByRole("button", { name: "Next material" }));
    expect(router.state.location.search).toBe("?revision=note-10-r1");
    expect(nav().getByRole("button", { name: "Next material" })).toBeDisabled();
    await user.selectOptions(nav().getByRole("combobox"), "0");
    expect(router.state.location.search).toBe("?revision=note-1-r1");
    await user.click(screen.getByRole("link", { name: "← Materials" }));
    expect(router.state.location.pathname + router.state.location.search).toBe(
      path,
    );
    expect(
      requests.every(
        (r) => r.method === "GET" && !r.url.includes("/unrelated"),
      ),
    ).toBe(true);
  });

  it("keeps search and category in the return context of an exact material link", async () => {
    const { user, router } = renderRegion({
      [LIST_READ]: () =>
        listOf([
          material("sources", "service", "application/zip"),
          material("openapi", "shop", "application/yaml"),
        ]),
    });
    await screen.findByRole("link", { name: "sources/service" });
    await user.click(screen.getByRole("button", { name: /Source code/ }));
    await user.type(
      screen.getByRole("searchbox", { name: "Search materials" }),
      "service",
    );
    expect(screen.queryByRole("link", { name: "openapi/shop" })).toBeNull();
    const link = screen.getByRole("link", { name: "sources/service" });
    expect(link).toHaveAttribute(
      "href",
      `/projects/${PROJECT}/artifacts/sources/service?revision=service-r1`,
    );
    await user.click(link);
    expect(router.state.location.state).toMatchObject({
      returnTo: `/projects/${PROJECT}/artifacts?materialsKind=source&materialsSearch=service`,
      returnLabel: "Materials",
    });
  });

  it("qualifies paged search and clears local filters without losing its namespace or cursor", async () => {
    const { user, requests, router } = renderRegion(
      {
        [LIST_READ]: () =>
          json(
            page(
              [material("sources", "service", "application/zip")],
              "next-page",
            ),
          ),
      },
      `/projects/${PROJECT}/artifacts?artifactsNamespace=sources&artifactsCursor=page-2&materialsKind=docs&materialsSearch=missing`,
    );
    expect(await screen.findByText("No matching materials")).toBeVisible();
    expect(
      screen.getByRole("searchbox", { name: "Search this page" }),
    ).toHaveValue("missing");
    expect(
      screen.getByText(/Search, categories and counts apply to this page/),
    ).toBeVisible();
    const reads = requests.length;
    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(
      await screen.findByRole("link", { name: "sources/service" }),
    ).toBeVisible();
    expect(router.state.location.search).toBe(
      "?artifactsNamespace=sources&artifactsCursor=page-2",
    );
    expect(requests).toHaveLength(reads);
  });

  it("groups materials by kind with their format, size, Git commit and lock", async () => {
    const { requests } = renderRegion({
      [LIST_READ]: () =>
        listOf([
          material("artifacts", "notes", "text/plain", { frozen: true }),
          material("docs", "readme", "text/markdown"),
          material("sources", "service", "application/zip", { gitSource }),
          material("openapi", "shop", "application/yaml"),
          material("outputs", "report", "text/markdown"),
        ]),
    });

    const headings = await screen.findAllByRole("heading", { level: 3 });
    expect(headings.map((heading) => heading.textContent)).toEqual([
      "Source code",
      "API spec",
      "Docs",
      "Other",
    ]);
    const docs = within(screen.getByRole("region", { name: "Docs" }));
    expect(
      within(docs.getByRole("list"))
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual(["readme", "report"]);
    // Everything fits one page: the counts are totals.
    expect(docs.getByText("2")).toHaveClass("ui-list-section-count");
    expect(screen.queryByText("on this page")).toBeNull();
    expect(screen.queryByText(/Grouped by kind within this page/)).toBeNull();
    // Long names wrap in full instead of being cut off.
    expect(
      docs.getByRole("link", { name: "docs/readme" }).closest(".ui-row-title"),
    ).toHaveAttribute("data-clamp", "none");
    expect(docs.getByRole("link", { name: "docs/readme" })).toHaveAttribute(
      "href",
      `/projects/${PROJECT}/artifacts/docs/readme?revision=readme-r1`,
    );
    const source = within(screen.getByRole("region", { name: "Source code" }));
    expect(source.getByText("ZIP")).toBeInTheDocument();
    expect(source.getByText("2.0 KiB")).toBeInTheDocument();
    expect(
      source.getByRole("button", { name: "Copy Git commit" }),
    ).toBeInTheDocument();
    expect(source.getByTitle(COMMIT)).toHaveTextContent("aaaaaaaa…aaaa");
    const other = within(screen.getByRole("region", { name: "Other" }));
    expect(other.getByText("Locked")).toBeInTheDocument();
    expect(new URL(requests[0]!.url).searchParams.has("namespace")).toBeFalsy();
    const materialRead = requests.find(
      (request) =>
        new URL(request.url).pathname === `/v1/projects/${PROJECT}/artifacts`,
    )!;
    expect(new URL(materialRead.url).searchParams.get("order")).toBe(
      "material",
    );
  });

  it("keeps the namespace filter valid and in the URL, and resets the page", async () => {
    const { router, requests, user } = renderRegion({
      [LIST_READ]: ({ url }) =>
        url.searchParams.get("namespace") === "docs"
          ? listOf([])
          : json(page([material("docs", "readme", "text/markdown")], "page-2")),
    });
    await screen.findByRole("link", { name: "docs/readme" });
    await user.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() =>
      expect(router.state.location.search).toBe("?artifactsCursor=page-2"),
    );

    await user.click(screen.getByText("All namespaces"));
    const field = screen.getByPlaceholderText("all namespaces");
    await user.type(field, "bad name");
    await user.click(screen.getByRole("button", { name: "Apply" }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "A namespace uses 1–128 letters",
    );
    expect(router.state.location.search).toBe("?artifactsCursor=page-2");

    await user.clear(field);
    await user.type(field, "docs");
    await user.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() =>
      expect(router.state.location.search).toBe("?artifactsNamespace=docs"),
    );
    expect(
      await screen.findByText("Nothing in the docs namespace"),
    ).toBeVisible();
    expect(
      requests.some(
        (request) =>
          new URL(request.url).searchParams.get("namespace") === "docs" &&
          !new URL(request.url).searchParams.has("cursor"),
      ),
    ).toBe(true);

    await user.click(
      screen.getByRole("button", { name: "Show all namespaces" }),
    );
    await waitFor(() => expect(router.state.location.search).toBe(""));
    expect(
      await screen.findByRole("link", { name: "docs/readme" }),
    ).toBeVisible();
  });

  it("says the kind groups cover one page when the list has more pages", async () => {
    const { router, user } = renderRegion({
      [LIST_READ]: ({ url }) =>
        url.searchParams.get("cursor") === "page-2"
          ? listOf([material("openapi", "shop", "application/yaml")])
          : json(
              page(
                [
                  material("sources", "service", "application/zip"),
                  material("sources", "worker", "application/zip"),
                ],
                "page-2",
              ),
            ),
    });

    const source = within(
      await screen.findByRole("region", { name: "Source code" }),
    );
    expect(source.getByText("2")).toHaveClass("ui-list-section-count");
    expect(source.getByText("on this page")).toBeVisible();
    expect(
      screen.getByText(/Search, categories and counts apply to this page/),
    ).toBeVisible();
    // A kind can live on a later page only.
    expect(screen.queryByRole("region", { name: "API spec" })).toBeNull();

    // A later page is partial as well, even when it is the last one.
    await user.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() =>
      expect(router.state.location.search).toBe("?artifactsCursor=page-2"),
    );
    const api = within(await screen.findByRole("region", { name: "API spec" }));
    expect(api.getByText("on this page")).toBeVisible();
    expect(
      screen.getByText(/Search, categories and counts apply to this page/),
    ).toBeVisible();
  });

  it("suggests the document format before opening technical details and keeps manual choices", async () => {
    const { user } = renderRegion(
      { [LIST_READ]: () => listOf([]) },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );
    const picker = await screen.findByRole("dialog", { name: "Add material" });
    await user.click(within(picker).getByRole("button", { name: "Docs" }));
    const form = within(screen.getByRole("dialog", { name: "Docs" }));
    const input = form.getByLabelText("Drop a file here");
    await user.upload(input, new File(["sample"], "guide.pdf"));
    expect(form.getByLabelText("Name")).toHaveValue("guide");
    expect(form.getByLabelText("Media type")).toHaveValue("application/pdf");
    const more = form.getByText(/Technical details/);
    expect(more.closest("details")).not.toHaveAttribute("open");
    await user.click(more);
    await user.selectOptions(form.getByLabelText("File format"), "text/plain");
    await user.upload(input, new File(["sample"], "notes.md"));
    expect(form.getByLabelText("Name")).toHaveValue("notes");
    expect(form.getByLabelText("Media type")).toHaveValue("text/plain");
  });

  it("opens the Add material sheet from ?add=artifact and keeps other filters", async () => {
    const { router, user } = renderRegion(
      { [LIST_READ]: () => listOf([]) },
      `/projects/${PROJECT}/artifacts?add=artifact&artifactsNamespace=docs`,
    );

    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    const kinds = within(
      within(sheet).getByRole("list", { name: "Kinds of material" }),
    ).getAllByRole("button");
    expect(kinds.map((kind) => kind.getAttribute("aria-label"))).toEqual([
      "Import Git repository",
      "Source code ZIP",
      "OpenAPI",
      "Engagement",
      "LikeC4",
      "Docs",
      "Diffs",
      "Other",
    ]);
    expect(
      within(sheet).getByRole("button", { name: "OpenAPI" }),
    ).toHaveAccessibleDescription("API spec in YAML or JSON");
    expect(
      within(sheet).getByRole("link", { name: "Git key in Settings" }),
    ).toHaveAttribute("href", "/operations/settings#repository-access");

    await user.keyboard("{Escape}");
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    );
    expect(router.state.location.search).toBe("?artifactsNamespace=docs");
    const add = screen.getByRole("button", { name: "Add material" });
    await waitFor(() => expect(add).toHaveFocus());

    await user.click(add);
    expect(router.state.location.search).toBe(
      "?artifactsNamespace=docs&add=artifact",
    );
    await user.click(
      within(screen.getByRole("dialog", { name: "Add material" })).getByRole(
        "button",
        { name: "Close material choices" },
      ),
    );
    await waitFor(() => expect(add).toHaveFocus());
    expect(router.state.location.search).toBe("?artifactsNamespace=docs");
  });

  it("uploads an engagement with its typed suggestion and exact-result link", async () => {
    const content = JSON.stringify(engagement);
    let stored = false;
    const created = material("engagement", "staging", ENGAGEMENT_MEDIA_TYPE, {
      size: content.length,
    });
    const { user, sent } = renderRegion(
      {
        [LIST_READ]: () => listOf(stored ? [created] : []),
        [WRITE]: ({ params }) => {
          expect(params).toMatchObject({
            namespace: "engagement",
            name: "staging",
          });
          stored = true;
          return json(artifactWrite(created), 201, {
            ETag: `"${created.artifact.revision}"`,
          });
        },
      },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );
    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    await user.click(within(sheet).getByRole("button", { name: "Engagement" }));
    const upload = screen.getByRole("dialog", {
      name: "Engagement",
    });
    expect(within(upload).getByLabelText("Namespace")).toHaveValue(
      "engagement",
    );
    expect(within(upload).getByLabelText("Media type")).toHaveValue(
      ENGAGEMENT_MEDIA_TYPE,
    );
    await user.upload(
      within(upload).getByLabelText("Drop a file here"),
      new File([content], "staging.json", { type: "application/json" }),
    );
    expect(within(upload).getByLabelText("Media type")).toHaveValue(
      ENGAGEMENT_MEDIA_TYPE,
    );
    await user.click(
      within(upload).getByRole("button", {
        name: "Add material",
      }),
    );
    const notice = await screen.findByRole("status", {
      name: "Material added to this project",
    });
    expect(
      within(notice).getByRole("link", { name: "Open material" }),
    ).toHaveAttribute(
      "href",
      `/projects/${PROJECT}/artifacts/engagement/staging?revision=staging-r1`,
    );
    const [request] = sent("PUT", "/artifacts/engagement/staging");
    expect(request).toBeDefined();
    expect(request!.headers.get("Content-Type")).toBe(ENGAGEMENT_MEDIA_TYPE);
    await expect(request!.text()).resolves.toBe(content);
  });

  it("uploads a material with its kind's suggestions and announces the next steps", async () => {
    let stored = false;
    const content = "openapi: 3.1.0";
    const created = material("openapi", "shop", "application/yaml", {
      size: content.length,
    });
    const { router, sent, user } = renderRegion(
      {
        [LIST_READ]: () => listOf(stored ? [created] : []),
        [WRITE]: ({ params }) => {
          expect(params).toMatchObject({ namespace: "openapi", name: "shop" });
          stored = true;
          return json(artifactWrite(created), 201, {
            ETag: `"${created.artifact.revision}"`,
          });
        },
      },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );

    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    await user.click(within(sheet).getByRole("button", { name: "OpenAPI" }));
    const upload = screen.getByRole("dialog", { name: "OpenAPI" });
    expect(
      within(upload).getByRole("button", { name: "Close upload dialog" }),
    ).toHaveFocus();
    expect(within(upload).getByLabelText("Namespace")).toHaveValue("openapi");
    expect(within(upload).getByLabelText("Media type")).toHaveValue(
      "application/yaml",
    );
    await user.upload(
      within(upload).getByLabelText("Drop a file here"),
      new File([content], "shop.yaml", {
        type: "application/x-yaml",
      }),
    );
    expect(within(upload).getByLabelText("Name")).toHaveValue("shop");
    expect(within(upload).getByLabelText("Media type")).toHaveValue(
      "application/yaml",
    );
    await user.click(
      within(upload).getByRole("button", { name: "Add material" }),
    );

    const notice = await screen.findByRole("status", {
      name: "Material added to this project",
    });
    // The notice (state) and the closed sheet (URL) commit separately.
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    );
    expect(notice).toHaveTextContent("openapi/shop");
    expect(notice).toHaveTextContent("API spec · YAML · 14 B");
    expect(
      within(notice).getByRole("button", { name: "Copy revision" }),
    ).toBeInTheDocument();
    expect(
      within(notice).getByRole("link", { name: "Open material" }),
    ).toHaveAttribute(
      "href",
      `/projects/${PROJECT}/artifacts/openapi/shop?revision=shop-r1`,
    );
    expect(
      within(notice).getByRole("link", { name: "Start a check" }),
    ).toHaveAttribute(
      "href",
      `/checks/new?project=${PROJECT}&material=shop&namespace=openapi&revision=shop-r1`,
    );
    expect(
      within(notice).getByRole("link", { name: "Run a workflow" }),
    ).toHaveAttribute(
      "href",
      `/projects/${PROJECT}/workflows?material=shop&namespace=openapi&revision=shop-r1`,
    );
    await waitFor(() => expect(notice).toHaveFocus());
    await waitFor(() => expect(router.state.location.search).toBe(""));
    expect(
      await screen.findByRole("link", { name: "openapi/shop" }),
    ).toBeVisible();

    const put = sent("PUT", "/openapi/shop")[0]!;
    expect(put.headers.get("If-None-Match")).toBe("*");
    expect(put.headers.get("If-Match")).toBeNull();
    expect(put.headers.get("Content-Type")).toBe("application/yaml");

    await user.click(within(notice).getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("status", { name: /Material added/ })).toBeNull();
    expect(screen.getByRole("button", { name: "Add material" })).toHaveFocus();
  });

  it("explains a refused create and never retries it", async () => {
    const { requests, user } = renderRegion(
      {
        [LIST_READ]: () => listOf([]),
        [WRITE]: () => failure(409, "conflict", "resource state changed"),
      },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );
    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    const docsKind = within(sheet).getByRole("button", { name: "Docs" });
    await user.click(docsKind);
    const upload = screen.getByRole("dialog", { name: "Docs" });
    await user.upload(
      within(upload).getByLabelText("Drop a file here"),
      new File(["# Readme"], "readme.md", { type: "text/markdown" }),
    );
    await user.click(
      within(upload).getByRole("button", { name: "Add material" }),
    );

    expect(await within(upload).findByRole("alert")).toHaveTextContent(
      /binding changed/,
    );
    expect(upload).toHaveTextContent("Nothing was replaced");
    expect(requests.filter((request) => request.method === "PUT")).toHaveLength(
      1,
    );
    await user.click(
      within(upload).getByRole("button", { name: "Close upload dialog" }),
    );
    await waitFor(() => expect(docsKind).toHaveFocus());
    expect(
      screen.getByRole("dialog", { name: "Add material" }),
    ).toBeInTheDocument();
  });

  /** Starts a Docs upload whose PUT stays pending until it is aborted. */
  async function startPendingUpload() {
    let signal: AbortSignal | undefined;
    const { requests, user } = renderRegion(
      {
        [LIST_READ]: () => listOf([]),
        [WRITE]: ({ request }) => {
          signal = request.signal;
          return new Promise<Response>((_resolve, reject) =>
            request.signal.addEventListener("abort", () =>
              reject(new DOMException("aborted", "AbortError")),
            ),
          );
        },
      },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );
    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    const kind = within(sheet).getByRole("button", { name: "Docs" });
    await user.click(kind);
    const upload = screen.getByRole("dialog", { name: "Docs" });
    // Closing cancels the upload, which may still have been stored.
    expect(upload).toHaveAccessibleDescription(
      /Closing this dialog cancels a running upload\. .* it may already be stored\./,
    );
    await user.upload(
      within(upload).getByLabelText("Drop a file here"),
      new File(["# Readme"], "readme.md", { type: "text/markdown" }),
    );
    await user.click(
      within(upload).getByRole("button", { name: "Add material" }),
    );
    await waitFor(() => expect(signal).toBeDefined());
    expect(
      within(upload).getByRole("button", { name: "Uploading…" }),
    ).toBeDisabled();
    const listReads = () =>
      requests.filter(
        (request) =>
          request.method === "GET" && new URL(request.url).pathname === LIST,
      ).length;
    return {
      user,
      kind,
      upload,
      listReadsBefore: listReads(),
      listReads,
      aborted: () => signal?.aborted,
    };
  }

  it("cancels a running upload, then refetches the list for a stored write", async () => {
    const pending = await startPendingUpload();
    const cancel = within(pending.upload).getByRole("button", {
      name: "Cancel upload",
    });
    expect(cancel).toBeEnabled();
    await act(async () => {
      await pending.user.click(cancel);
    });

    expect(pending.aborted()).toBe(true);
    expect(pending.upload).not.toBeInTheDocument();
    await waitFor(() =>
      expect(pending.listReads()).toBeGreaterThan(pending.listReadsBefore),
    );
    await waitFor(() => expect(pending.kind).toHaveFocus());
    expect(
      screen.getByRole("dialog", { name: "Add material" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("status", { name: /Material added/ })).toBeNull();
  });

  it("aborts a running upload when its dialog closes with Escape", async () => {
    const pending = await startPendingUpload();
    await act(async () => {
      await pending.user.keyboard("{Escape}");
    });

    expect(pending.aborted()).toBe(true);
    expect(pending.upload).not.toBeInTheDocument();
    await waitFor(() =>
      expect(pending.listReads()).toBeGreaterThan(pending.listReadsBefore),
    );
    expect(
      screen.getByRole("dialog", { name: "Add material" }),
    ).toBeInTheDocument();
  });

  it("imports a Git repository and shows the recorded commit", async () => {
    let imported = false;
    const result = material("sources", "source", "application/zip", {
      size: 123,
      gitSource,
    });
    const { requests, user } = renderRegion(
      {
        [LIST_READ]: () => listOf(imported ? [result] : []),
        [METADATA]: () => failure(404),
        [GIT_IMPORT]: () => {
          imported = true;
          return json(gitImported(result), 201);
        },
      },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );
    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    await user.click(
      within(sheet).getByRole("button", { name: "Import Git repository" }),
    );
    const dialog = screen.getByRole("dialog", {
      name: "Import Git repository",
    });
    expect(within(dialog).getByLabelText("Repository URL")).toHaveFocus();
    await user.type(
      within(dialog).getByLabelText("Repository URL"),
      "https://example.test/repo.git",
    );
    await user.type(
      within(dialog).getByLabelText("Branch or tag (optional)"),
      "main",
    );
    await user.click(
      within(dialog).getByRole("button", { name: "Import snapshot" }),
    );

    const notice = await screen.findByRole("status", {
      name: "Git repository imported into this project",
    });
    expect(notice).toHaveTextContent("sources/source");
    expect(notice).toHaveTextContent("https://example.test:443/repo.git");
    expect(notice).toHaveTextContent("main");
    expect(
      within(notice).getByRole("button", { name: "Copy Git commit" }),
    ).toBeInTheDocument();
    expect(within(notice).getByTitle(COMMIT)).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    const post = requests.find((request) => request.method === "POST")!;
    expect(post.headers.get("If-None-Match")).toBe("*");
    expect(await post.json()).toEqual({
      mode: "snapshot",
      repositoryUrl: "https://example.test/repo.git",
      ref: "main",
    });
    // The new material lists its commit as well.
    const row = await screen.findByRole("link", { name: "sources/source" });
    expect(
      within(row.closest("li")!).getByRole("button", {
        name: "Copy Git commit",
      }),
    ).toBeInTheDocument();
  });

  it("asks before replacing an existing binding and refuses a locked one", async () => {
    const existing = material("sources", "source", "application/zip", {
      artifact: {
        namespace: "sources",
        name: "source",
        revision: "rev-before",
      },
    });
    const locked = material("sources", "pinned", "application/zip", {
      artifact: {
        namespace: "sources",
        name: "pinned",
        revision: "rev-pinned",
      },
      frozen: true,
    });
    const { requests, user } = renderRegion(
      {
        [LIST_READ]: () => listOf([existing, locked]),
        [METADATA]: ({ params }) =>
          json(params.name === "pinned" ? locked : existing),
        [GIT_IMPORT]: () =>
          json(
            gitImported({
              ...existing,
              artifact: { ...existing.artifact, revision: "rev-after" },
              size: 123,
            }),
          ),
      },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );
    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    await user.click(
      within(sheet).getByRole("button", { name: "Import Git repository" }),
    );
    const dialog = screen.getByRole("dialog", {
      name: "Import Git repository",
    });
    await user.type(
      within(dialog).getByLabelText("Repository URL"),
      "https://example.test/repo.git",
    );
    const name = within(dialog).getByLabelText("Name");
    await user.clear(name);
    await user.type(name, "pinned");
    const submit = within(dialog).getByRole("button", {
      name: "Import snapshot",
    });
    await user.click(submit);
    expect(
      await within(dialog).findByText(
        "It is locked and cannot be replaced. Choose another name.",
      ),
    ).toBeVisible();
    expect(within(dialog).getByText("rev-pinned")).toBeVisible();
    expect(within(dialog).queryByLabelText("Replace this revision")).toBeNull();
    expect(submit).toBeDisabled();

    await user.clear(name);
    await user.type(name, "source");
    expect(submit).toBeEnabled();
    await user.click(submit);
    expect(await within(dialog).findByText("rev-before")).toBeVisible();
    expect(submit).toBeDisabled();
    await user.click(within(dialog).getByLabelText("Replace this revision"));
    await user.click(submit);
    await screen.findByRole("status", {
      name: "Git repository imported into this project",
    });
    const posts = requests.filter((request) => request.method === "POST");
    expect(posts).toHaveLength(1);
    expect(posts[0]!.headers.get("If-Match")).toBe('"rev-before"');
    expect(posts[0]!.headers.get("If-None-Match")).toBeNull();
  });

  it("cancels a pending Git import and returns to its kind", async () => {
    let signal: AbortSignal | undefined;
    const { user } = renderRegion(
      {
        [LIST_READ]: () => listOf([]),
        [METADATA]: () => failure(404),
        [GIT_IMPORT]: ({ request }) => {
          signal = request.signal;
          return new Promise<Response>((_resolve, reject) =>
            request.signal.addEventListener("abort", () =>
              reject(new DOMException("aborted", "AbortError")),
            ),
          );
        },
      },
      `/projects/${PROJECT}/artifacts?add=artifact`,
    );
    const sheet = await screen.findByRole("dialog", { name: "Add material" });
    const gitKind = within(sheet).getByRole("button", {
      name: "Import Git repository",
    });
    await user.click(gitKind);
    const dialog = screen.getByRole("dialog", {
      name: "Import Git repository",
    });
    await user.type(
      within(dialog).getByLabelText("Repository URL"),
      "https://example.test/repo.git",
    );
    await user.click(
      within(dialog).getByRole("button", { name: "Import snapshot" }),
    );
    await waitFor(() => expect(signal).toBeDefined());
    await act(async () => {
      await user.click(
        within(dialog).getByRole("button", { name: "Cancel import" }),
      );
    });
    expect(signal?.aborted).toBe(true);
    expect(dialog).not.toBeInTheDocument();
    expect(
      screen.getByRole("dialog", { name: "Add material" }),
    ).toBeInTheDocument();
    await waitFor(() => expect(gitKind).toHaveFocus());
  });
});
