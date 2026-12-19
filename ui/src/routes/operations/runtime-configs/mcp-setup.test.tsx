import { act, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { useQuery } from "@tanstack/react-query";

import type {
  RuntimeConfigResource,
  RuntimeLabelBinding,
} from "../../../api/operations";
import { listAllRuntimeLabels } from "../../../api/operations";
import { usePublicAPI } from "../../../api/context";
import { queryKeys } from "../../../api/query-keys";
import { fakeServer } from "../../../test/fake-server";
import { renderWithAPI } from "../../../test/render";
import { failure, json, page } from "../../../test/responses";
import { MCPSetupAction } from "./mcp-setup";
import { RuntimeBindingsDialog } from "./bindings";
import { exactKey } from "./identity";

const endpoint = "https://gateway.example/docs/mcp";
const token = "fixture-restricted-mcp-key-only";
const digest = `sha256:${"a".repeat(64)}`;
const metadata = {
  credentialId: "docs-key",
  kind: "mcp-gateway-key@1",
  createdBy: "user_local",
  createdAt: "2026-12-19T00:00:00Z",
} as const;
const resource: RuntimeConfigResource = {
  ref: { name: "docs", version: "1", digest },
  document: {
    apiVersion: "contractor/v1alpha1",
    kind: "RuntimeConfig",
    metadata: { name: "docs", version: "1" },
    spec: {
      worker: {
        mcp: {
          endpoint,
          credential: "docs-key",
          connectTimeoutSeconds: 10,
          rpcTimeoutSeconds: 60,
        },
      },
    },
  },
  builtIn: false,
  createdBy: "user_local",
  createdAt: metadata.createdAt,
};
const binding: RuntimeLabelBinding = {
  label: "docs-read",
  config: resource.ref,
  revision: "1",
  createdBy: "user_local",
  updatedBy: "user_local",
  createdAt: metadata.createdAt,
  updatedAt: metadata.createdAt,
  summary: {
    mcp: { state: "configured", valueDigest: digest },
    otherSections: [],
  },
};

it("resumes each unfinished Operations step with its original mutation identity and no retained secret", async () => {
  const receipts = new Map<string, { key: string | null; body: string }>();
  const calls = new Map<string, { key: string | null; body: string }[]>();
  const reply = async (
    step: string,
    request: Request,
    response: () => Response,
  ) => {
    const body = await request.text();
    const value = { key: request.headers.get("Idempotency-Key"), body };
    calls.set(step, [...(calls.get(step) ?? []), value]);
    if (!receipts.has(step)) {
      receipts.set(step, value);
      throw new TypeError("fixture committed but reply was lost");
    }
    expect(value).toEqual(receipts.get(step));
    return response();
  };
  const view = renderWithAPI(<MCPSetupAction configs={[]} bindings={[]} />, {
    server: fakeServer({
      "GET /v1/configurations/{kind}": () => json(page([])),
      "POST /v1/operations/runtime-credentials": ({ request }) =>
        reply("credential", request, () => json(metadata, 201)),
      "POST /v1/operations/runtime-configs": ({ request }) =>
        reply("config", request, () =>
          json(resource, 201, { ETag: `"${digest}"` }),
        ),
      "PUT /v1/operations/runtime-labels/{label}": ({ request }) => {
        expect(request.headers.get("If-None-Match")).toBe("*");
        expect(request.headers.has("If-Match")).toBe(false);
        return reply("binding", request, () =>
          json(binding, 201, { ETag: '"1"' }),
        );
      },
    }),
  });
  await view.user.click(
    screen.getByRole("button", { name: "Set up MCP connection" }),
  );
  let dialog = screen.getByRole("dialog", {
    name: "Create Runtime credential",
  });
  await view.user.type(
    within(dialog).getByLabelText("Runtime credential ID"),
    "docs-key",
  );
  await view.user.type(
    within(dialog).getByLabelText("Approved MCP endpoint"),
    endpoint,
  );
  await view.user.type(
    within(dialog).getByLabelText("Restricted MCP key · write only"),
    token,
  );
  await view.user.click(
    within(dialog).getByRole("button", {
      name: "Create active Runtime credential",
    }),
  );
  await within(dialog).findByText("Public API is unavailable");
  expect(
    within(dialog).getByLabelText("Restricted MCP key · write only"),
  ).toHaveValue("");
  await view.user.click(
    within(dialog).getByRole("button", {
      name: "Close Runtime credential form",
    }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Set up MCP connection" }),
  );
  dialog = screen.getByRole("dialog", { name: "Create Runtime credential" });
  expect(within(dialog).getByLabelText("Runtime credential ID")).toHaveValue(
    "docs-key",
  );
  expect(within(dialog).getByLabelText("Approved MCP endpoint")).toHaveValue(
    endpoint,
  );
  expect(
    within(dialog).getByLabelText("Restricted MCP key · write only"),
  ).toHaveValue("");
  await view.user.type(
    within(dialog).getByLabelText("Restricted MCP key · write only"),
    token,
  );
  await view.user.click(
    within(dialog).getByRole("button", {
      name: "Create active Runtime credential",
    }),
  );
  dialog = await screen.findByRole("dialog", { name: "Publish RuntimeConfig" });
  expect(within(dialog).getByLabelText("MCP credential ID")).toHaveValue(
    "docs-key",
  );
  await view.user.type(
    within(dialog).getByLabelText("RuntimeConfig name"),
    "docs",
  );
  await view.user.click(
    within(dialog).getByRole("button", { name: "Publish RuntimeConfig" }),
  );
  await within(dialog).findByText("Public API is unavailable");
  await view.user.click(
    within(dialog).getByRole("button", { name: "Close RuntimeConfig form" }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Resume MCP connection setup" }),
  );
  dialog = screen.getByRole("dialog", { name: "Publish RuntimeConfig" });
  expect(within(dialog).getByLabelText("RuntimeConfig name")).toHaveValue(
    "docs",
  );
  await view.user.click(
    within(dialog).getByRole("button", { name: "Publish RuntimeConfig" }),
  );
  dialog = await screen.findByRole("dialog", {
    name: "Runtime label bindings",
  });
  await view.user.type(within(dialog).getByLabelText("New label"), "docs-read");
  await view.user.click(
    within(dialog).getByRole("button", { name: "Create binding" }),
  );
  await within(dialog).findByText("Public API is unavailable");
  await view.user.click(
    within(dialog).getByRole("button", { name: "Close Runtime bindings" }),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Resume MCP connection setup" }),
  );
  dialog = screen.getByRole("dialog", { name: "Runtime label bindings" });
  expect(within(dialog).getByLabelText("New label")).toHaveValue("docs-read");
  await view.user.click(
    within(dialog).getByRole("button", { name: "Create binding" }),
  );
  await screen.findByRole("dialog", { name: "Connection configured" });
  expect([...calls.values()].map((values) => values.length)).toEqual([2, 2, 2]);
  expect(receipts.size).toBe(3);
  expect(document.body.textContent).not.toContain(token);
  expect(JSON.stringify(localStorage)).not.toContain(token);
  expect(JSON.stringify(sessionStorage)).not.toContain(token);
  expect(JSON.parse(receipts.get("config")!.body)).toEqual({
    apiVersion: "contractor/v1alpha1",
    kind: "RuntimeConfig",
    metadata: resource.document.metadata,
    spec: resource.document.spec,
  });
});

it("explicitly reconciles a key reference after lost secret input without another credential creation", async () => {
  const view = renderWithAPI(<MCPSetupAction configs={[]} bindings={[]} />, {
    server: fakeServer({
      "GET /v1/configurations/{kind}": () => json(page([])),
      "GET /v1/operations/runtime-credentials/{credentialId}": () =>
        json(metadata),
    }),
  });
  await view.user.click(
    screen.getByRole("button", { name: "Set up MCP connection" }),
  );
  const dialog = screen.getByRole("dialog", {
    name: "Create Runtime credential",
  });
  await view.user.type(
    within(dialog).getByLabelText("Runtime credential ID"),
    "docs-key",
  );
  await view.user.type(
    within(dialog).getByLabelText("Approved MCP endpoint"),
    endpoint,
  );
  await view.user.click(
    within(dialog).getByRole("button", { name: "Use existing key reference" }),
  );
  await screen.findByRole("dialog", { name: "Publish RuntimeConfig" });
  await waitFor(() =>
    expect(
      view.requests.filter((request) => request.method !== "GET"),
    ).toHaveLength(0),
  );
  expect(document.querySelector('input[type="password"]')).toBeNull();
});

it("requires an explicit reload and reviewed revision after a concurrent MCP rebind", async () => {
  const proposed: RuntimeConfigResource = {
    ...resource,
    document: {
      ...resource.document,
      metadata: { ...resource.document.metadata, version: "2" },
    },
    ref: { ...resource.ref, version: "2", digest: `sha256:${"b".repeat(64)}` },
  };
  const concurrent: RuntimeConfigResource = {
    ...resource,
    document: {
      ...resource.document,
      metadata: { ...resource.document.metadata, version: "3" },
    },
    ref: { ...resource.ref, version: "3", digest: `sha256:${"c".repeat(64)}` },
  };
  let saved = binding;
  let rejectReload = false;
  const writes: Request[] = [];
  function Bindings() {
    const api = usePublicAPI();
    const labels = useQuery({
      queryKey: queryKeys.operations.runtimeLabels.list(),
      queryFn: () => listAllRuntimeLabels(api),
      retry: false,
    });
    return labels.data === undefined ? null : (
      <RuntimeBindingsDialog
        target={proposed}
        configs={[resource, proposed, concurrent]}
        bindings={labels.data.items}
        onClose={() => undefined}
      />
    );
  }
  const view = renderWithAPI(<Bindings />, {
    server: fakeServer({
      "GET /v1/operations/runtime-labels": () =>
        rejectReload
          ? failure(503, "storage_transaction_conflict", "Refresh failed")
          : json(page([saved])),
      "PUT /v1/operations/runtime-labels/{label}": ({ request }) => {
        writes.push(request.clone());
        if (writes.length === 1) {
          expect(request.headers.get("If-Match")).toBe('"1"');
          saved = { ...binding, config: concurrent.ref, revision: "2" };
          return failure(
            412,
            "precondition_failed",
            "Binding changed concurrently",
          );
        }
        expect(request.headers.get("If-Match")).toBe('"2"');
        saved = { ...binding, config: proposed.ref, revision: "3" };
        return json(saved, 200, { ETag: '"3"' });
      },
    }),
  });
  await view.user.selectOptions(
    await screen.findByLabelText("RuntimeConfig for docs-read"),
    exactKey(proposed.ref),
  );
  await view.user.click(
    screen.getByRole("button", { name: "Rebind with current revision" }),
  );
  await screen.findByText("Binding changed in another view.");
  expect(writes).toHaveLength(1);
  expect(
    screen.getByRole("button", { name: "Rebind with current revision" }),
  ).toBeDisabled();
  await act(async () => {
    view.queryClient.setQueryData(
      queryKeys.operations.runtimeLabels.list(),
      page([saved]),
    );
  });
  await screen.findByText("Current binding revision 2");
  expect(screen.getByText("Binding changed in another view.")).toBeVisible();
  expect(
    screen.getByRole("button", { name: "Rebind with current revision" }),
  ).toBeDisabled();
  expect(
    screen.getByRole("button", { name: "Remove binding docs-read" }),
  ).toBeDisabled();
  rejectReload = true;
  await view.user.click(screen.getByRole("button", { name: "Reload binding" }));
  await screen.findByText("Refresh failed");
  expect(
    screen.getByRole("button", { name: "Rebind with current revision" }),
  ).toBeDisabled();
  rejectReload = false;

  await view.user.click(screen.getByRole("button", { name: "Reload binding" }));
  await waitFor(() =>
    expect(
      screen.getByRole("button", { name: "Rebind with current revision" }),
    ).toBeEnabled(),
  );
  expect(writes).toHaveLength(1);
  await view.user.click(
    screen.getByRole("button", { name: "Rebind with current revision" }),
  );
  await waitFor(() => expect(writes).toHaveLength(2));
  expect(writes[1]!.headers.get("Idempotency-Key")).not.toBe(
    writes[0]!.headers.get("Idempotency-Key"),
  );
});
