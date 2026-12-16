import { screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { RunSummary } from "../../api/runs";
import { workflow } from "../../modules/assistant/conversation";
import { renderApplication } from "../../test/application";
import {
  emptyPageOrNotFound,
  failure,
  json,
  noContent,
  page,
} from "../../test/responses";

const id = "chat-ui-" + "d".repeat(32);
function message(runId: string, changes: Partial<RunSummary> = {}): RunSummary {
  return {
    workflow,
    runId,
    labels: {
      "assistant.ui": "chat",
      "assistant.chat": id,
      "assistant.intent": "brief",
    },
    state: "succeeded",
    deletable: true,
    createdAt: "2026-12-10T12:15:00Z",
    updatedAt: "2026-12-10T12:15:01Z",
    ...changes,
  };
}
const historyDelete = () =>
  screen.findByRole("button", { name: /Delete chat — Weekly brief/ });
const confirm = () =>
  within(screen.getByRole("alertdialog")).getByRole("button", {
    name: "Delete chat",
  });
const scoped = (url: URL) =>
  url.searchParams.getAll("label").includes("assistant.chat=" + id);

describe("Assistant deletion", () => {
  it("discards a pinned draft only on confirmation and keeps a different active draft", async () => {
    const { user, sent } = renderApplication("/assistant");
    const input = await screen.findByLabelText("Message Assistant");
    await user.type(input, "First draft");
    await user.click(
      screen.getByRole("button", { name: "Pin for this session" }),
    );
    await user.click(screen.getByRole("button", { name: "New chat" }));
    await user.type(
      await screen.findByLabelText("Message Assistant"),
      "Keep this draft",
    );
    const remove = () =>
      screen.getByRole("button", { name: "Delete chat — First draft" });
    await user.click(remove());
    await user.keyboard("{Escape}");
    expect(remove()).toBeVisible();
    await user.click(remove());
    await user.click(confirm());
    await waitFor(() => expect(screen.queryByText("First draft")).toBeNull());
    expect(screen.getByLabelText("Message Assistant")).toHaveValue(
      "Keep this draft",
    );
    expect(sent("DELETE", "/runs")).toHaveLength(0);
  });

  it("checks the Server before discarding a draft after unconfirmed delivery", async () => {
    let saved: RunSummary | undefined;
    const { user, sent } = renderApplication("/assistant", {
      server: async (req, url) => {
        if (url.pathname === "/v1/runs" && req.method === "POST") {
          saved = message("run_lost", { labels: (await req.json()).labels });
          return failure(500);
        }
        if (url.pathname === "/v1/runs")
          return json(page(saved ? [saved] : []));
        if (url.pathname === "/v1/runs/run_lost" && req.method === "DELETE") {
          saved = undefined;
          return noContent();
        }
        return emptyPageOrNotFound(req, url);
      },
    });
    await user.type(
      await screen.findByLabelText("Message Assistant"),
      "Last week{Enter}",
    );
    await user.click(await screen.findByRole("button", { name: "Dismiss" }));
    await user.click(screen.getByRole("button", { name: "Delete chat" }));
    await screen.findByText(/1 message/);
    await user.click(confirm());
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(sent("DELETE", "/runs/run_lost")).toHaveLength(1);
    expect(saved).toBeUndefined();
  });

  it("checks all pages before deleting only the selected chat and scope", async () => {
    const all = Array.from({ length: 51 }, (_, i) => message("run_" + i));
    all[0] = message("run_0", { workflow: "assistant-chat@1" });
    const excluded = [
      message("run_unrecognized", { workflow: "assistant-chat@999" }),
      message("run_project", { projectId: "project_other" }),
      message("run_workflow", { workflow: "other@1" }),
      message("run_wrong", {
        labels: { "assistant.ui": "other", "assistant.chat": id },
      }),
      message("run_chat2", {
        labels: {
          "assistant.ui": "chat",
          "assistant.chat": "chat-ui-" + "a".repeat(32),
        },
      }),
    ];
    const deleted: string[] = [];
    const { user } = renderApplication("/assistant", {
      server: (req, url) => {
        if (url.pathname === "/v1/runs") {
          if (!scoped(url)) return json(page(deleted.length ? [] : [all[0]!]));
          expect(url.searchParams.getAll("label")).toContain(
            "assistant.ui=chat",
          );
          return url.searchParams.has("cursor")
            ? json(page([...all.slice(50), ...excluded]))
            : json(page(all.slice(0, 50), "page2"));
        }
        if (req.method === "DELETE") {
          deleted.push(url.pathname);
          return noContent();
        }
        return emptyPageOrNotFound(req, url);
      },
    });
    await user.click(await historyDelete());
    await screen.findByText(/51 messages/);
    expect(deleted).toEqual([]);
    await user.click(confirm());
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(deleted).toEqual(all.toReversed().map((r) => "/v1/runs/" + r.runId));
    expect(
      await screen.findByText("Your conversations will appear here."),
    ).toBeVisible();
  });

  it("blocks writes for incomplete history or a protected earlier message", async () => {
    let secondPage = false;
    const { user, sent } = renderApplication("/assistant", {
      server: (req, url) => {
        if (url.pathname === "/v1/runs") {
          if (url.searchParams.has("cursor"))
            return secondPage
              ? json(page([message("run_unreleased", { deletable: false })]))
              : failure(500);
          return json(
            page([message("run_first")], scoped(url) ? "next" : undefined),
          );
        }
        return emptyPageOrNotFound(req, url);
      },
    });
    await user.click(await historyDelete());
    await screen.findByText(/Could not verify/);
    expect(confirm()).toBeDisabled();
    secondPage = true;
    await user.click(screen.getByRole("button", { name: "Check again" }));
    await screen.findByText(/cannot be deleted yet/);
    expect(confirm()).toBeDisabled();
    expect(sent("DELETE", "/runs")).toHaveLength(0);
  });

  it("reconciles an interrupted delete and confirms only the remaining messages", async () => {
    let rows = [message("run_new"), message("run_old"), message("run_oldest")];
    const writes: string[] = [];
    const { user } = renderApplication("/assistant", {
      server: (req, url) => {
        if (url.pathname === "/v1/runs") return json(page(rows));
        if (req.method === "DELETE") {
          const runId = url.pathname.split("/").at(-1)!;
          writes.push(runId);
          rows = rows.filter((r) => r.runId !== runId);
          return runId === "run_old" ? failure(500) : noContent();
        }
        return emptyPageOrNotFound(req, url);
      },
    });
    await user.click(await historyDelete());
    await screen.findByText(/3 messages/);
    await user.click(confirm());
    await screen.findByText(/Deletion was interrupted/);
    await screen.findByText(/1 message/);
    expect(writes).toEqual(["run_oldest", "run_old"]);
    await user.click(confirm());
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(writes).toEqual(["run_oldest", "run_old", "run_new"]);
  });

  it("recognizes a lost final response without repeating a committed deletion", async () => {
    let writes = 0;
    const { user } = renderApplication("/assistant", {
      server: (req, url) => {
        if (url.pathname === "/v1/runs")
          return json(page(writes ? [] : [message("run_last")]));
        if (req.method === "DELETE") {
          writes++;
          return failure(500);
        }
        return emptyPageOrNotFound(req, url);
      },
    });
    await user.click(await historyDelete());
    await screen.findByText(/1 message/);
    await user.click(confirm());
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(
      await screen.findByText("Your conversations will appear here."),
    ).toBeVisible();
    expect(writes).toBe(1);
  });
});
