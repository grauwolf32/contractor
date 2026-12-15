import { fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { operations } from "../../api/operation-catalog";
import { renderApplication } from "../../test/application";
import { SERVER_OPERATIONS as base } from "./navigation";

describe("Library Operations", () => {
  it("makes every exact operation version discoverable without a discovery request", async () => {
    const { requests } = renderApplication(base, { capabilities: ["user"] });
    const inventory = await screen.findByLabelText("Server operation versions");
    const rows = within(inventory).getAllByRole("link");
    expect(rows.map((link) => link.getAttribute("href"))).toEqual(
      operations.map((op) => base + "/" + op.ref.replace("@", "/")),
    );
    expect(
      requests.some((r) => new URL(r.url).pathname.includes("operations")),
    ).toBe(false);
    expect(document.title).toBe("Operations · Library · Contractor");
  });

  it("filters by group, project effect, reference and slot with a local reset", async () => {
    const { router } = renderApplication(base);
    const input = await screen.findByRole("searchbox", {
      name: "Search operations",
    });
    const count = () =>
      within(screen.getByLabelText("Server operation versions")).getAllByRole(
        "link",
      ).length;
    fireEvent.click(screen.getByRole("button", { name: "Direct writes" }));
    expect(count()).toBe(operations.filter((o) => o.write).length);
    fireEvent.change(screen.getByRole("combobox", { name: "Group" }), {
      target: { value: "Documents" },
    });
    expect(count()).toBe(1);
    expect(
      screen.getByRole("article", { name: "document-apply@1" }),
    ).toHaveTextContent("The operation fails.");
    fireEvent.change(input, { target: { value: "SOURCE_REVISION" } });
    expect(count()).toBe(1);
    fireEvent.change(input, { target: { value: "document-merge@2" } });
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(router.state.location.search).toBe("");
    expect(count()).toBe(operations.length);
  });
  it("keeps the incoming search and origin while moving between exact versions", async () => {
    const source = {
      returnTo: "/operations/performance?range=7d",
      returnLabel: "Operations performance",
    };
    const { user, router } = renderApplication({
      pathname: base + "/document-compose/2",
      search: "?q=compose",
      state: source,
    });
    const detail = await screen.findByRole("article", {
      name: "document-compose@2",
    });
    expect(detail).toHaveTextContent("Compose Markdown from a selection");
    await user.click(within(detail).getByRole("link", { name: "v1" }));
    expect(router.state.location.pathname).toBe(base + "/document-compose/1");
    expect(
      screen.getByRole("article", { name: "document-compose@1" }),
    ).toHaveTextContent("Combine named Markdown sections");
    expect(
      screen.getByRole("link", { name: /Operations performance/ }),
    ).toHaveAttribute("href", source.returnTo);
    expect(
      screen.getByRole("link", { name: "All operations" }),
    ).toHaveAttribute("href", base + "?q=compose");
  });
  it("keeps a pinned detail outside a search and shows alternative inputs and writes", async () => {
    renderApplication(base + "/publish-findings/1?q=rebase");
    const detail = await screen.findByRole("article", {
      name: "publish-findings@1",
    });
    expect(detail).toHaveTextContent("2 alternatives");
    expect(detail).toHaveTextContent("candidates");
    expect(detail).toHaveTextContent("materials");
    expect(detail).toHaveTextContent("Writes Project findings.");
    expect(within(detail).getByLabelText("Results")).toHaveTextContent(
      "None declared.",
    );
  });
  it("describes variable files without presenting a wildcard as a file name", async () => {
    renderApplication(base + "/artifact-manifest-check/1");
    const detail = await screen.findByRole("article", {
      name: "artifact-manifest-check@1",
    });
    expect(detail).toHaveTextContent("One or more named files (all required)");
  });
  it.each(["document-merge", "document-merge/999", "missing/1"])(
    "never substitutes another version for %s",
    async (path) => {
      renderApplication(base + "/" + path);
      expect(
        await screen.findByText("Operation unavailable"),
      ).toBeInTheDocument();
      expect(screen.queryByRole("article")).not.toBeInTheDocument();
    },
  );
});
