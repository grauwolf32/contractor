import { screen, waitFor } from "@testing-library/react";
import { expect, it } from "vitest";
import { renderApplication } from "../../test/application";
import { runStatus, stageAttempt } from "../../test/builders-execution";
import { fakeServer, type Route } from "../../test/fake-server";
import { conflict, failure, json, page } from "../../test/responses";
import { deferred } from "../../test/deferred";

const question = {
  requestId: "question-one",
  question: "Which report format?",
  options: ["markdown", "json", "both"],
  expiresAt: "2026-12-17T17:00:00Z",
};
const accepted = {
  requestId: question.requestId,
  acceptedAt: "2026-12-16T18:00:00Z",
};

function setup(answer: Route, initial = question, heldStage?: string) {
  function waiting(form: typeof question) {
    const stage = heldStage ?? form.requestId;
    return runStatus("report", {
      state: "running",
      deletable: false,
      awaiting_input: true,
      humanInput: form,
      activeStageExecutionId: stage,
      attempts: [stageAttempt(stage, { state: "running" })],
    });
  }
  let current = waiting(initial);
  const server = fakeServer({
    "GET /v1/runs/{runId}": () => json(current),
    "GET /v1/runs/{runId}/artifacts": () => json(page([])),
    "POST /v1/runs/{runId}/input": answer,
  });
  const view = renderApplication("/runs/report", { server });
  return {
    user: view.user,
    server,
    next: (form: typeof question) => {
      current = waiting(form);
    },
    finish: (receipt = accepted) => {
      current = runStatus("report", { inputAcceptance: receipt });
    },
    cancel: () => {
      current = runStatus("report", { state: "cancelled" });
    },
  };
}
const select = (name = "Both") => screen.findByRole("radio", { name });
const submit = () => screen.getByRole("button", { name: "Send answer" });

it("holds an uncertain choice in memory and explicitly retries with the original key", async () => {
  const writes: Request[] = [];
  const h = setup(({ request }) => {
    writes.push(request.clone());
    if (writes.length === 1) return failure(500);
    h.finish();
    return json(accepted);
  });
  const field = await select();
  expect(submit()).toBeDisabled();
  await h.user.click(field);
  await h.user.click(submit());
  const retry = await screen.findByRole("button", {
    name: "Retry same answer",
  });
  expect(field).toBeDisabled();
  expect(writes).toHaveLength(1);
  await h.user.click(retry);
  await screen.findByText(/Answer accepted/);
  await waitFor(() =>
    expect(
      screen.queryByRole("radio", { name: "Both" }),
    ).not.toBeInTheDocument(),
  );
  expect(writes).toHaveLength(2);
  const key = writes[0]!.headers.get("Idempotency-Key");
  expect(key).toBeTruthy();
  expect(writes[1]!.headers.get("Idempotency-Key")).toBe(key);
  for (const request of writes)
    expect(await request.json()).toEqual({
      requestId: question.requestId,
      choice: "both",
    });
});

it("reconciles an accepted reply after a lost response without a second write", async () => {
  let count = 0;
  const h = setup(() => {
    count++;
    h.finish();
    throw new TypeError("disconnected");
  });
  await h.user.click(await select("JSON"));
  await h.user.click(submit());
  await screen.findByText(/Answer accepted/);
  expect(
    screen.queryByRole("button", { name: /Retry same answer/ }),
  ).toBeNull();
  expect(count).toBe(1);
});

it("never marks a pending write accepted and removes controls after cancellation", async () => {
  const pending = deferred<Response>();
  const h = setup(() => pending.promise);
  await h.user.click(await select("Markdown"));
  await h.user.click(submit());
  expect(screen.queryByText(/Answer accepted/)).toBeNull();
  expect(await screen.findByRole("button", { name: /Sending/ })).toBeDisabled();
  h.cancel();
  pending.resolve(conflict());
  await screen.findByText("Run was cancelled");
  expect(screen.queryByText(question.question)).toBeNull();
  expect(screen.queryByText(/Answer accepted/)).toBeNull();
});

it("removes the form on denial even when a stale snapshot remains", async () => {
  const h = setup(() => failure(404));
  await h.user.click(await select("Both"));
  await h.user.click(submit());
  await screen.findByText(/no longer available to you/);
  expect(screen.queryByText(question.question)).toBeNull();
});

it("reports an invalid choice and accepts a corrected answer with a new key", async () => {
  const keys: (string | null)[] = [];
  const h = setup(({ request }) => {
    keys.push(request.headers.get("Idempotency-Key"));
    if (keys.length === 1) return failure(400, "invalid_request");
    h.finish();
    return json(accepted);
  });
  await h.user.click(await select("JSON"));
  await h.user.click(submit());
  expect(await screen.findByText(/rejected this choice/)).toHaveAttribute(
    "role",
    "alert",
  );
  await h.user.click(await select("Markdown"));
  await h.user.click(submit());
  await screen.findByText(/Answer accepted/);
  expect(keys).toHaveLength(2);
  expect(keys[0]).not.toBe(keys[1]);
});

it("removes controls when the Server closes a question even if the cached deadline is later", async () => {
  const h = setup(() => conflict());
  await h.user.click(await select());
  await h.user.click(submit());
  await screen.findByText(/This question has closed/);
  expect(screen.queryByRole("radio")).toBeNull();
  expect(screen.queryByText(/Answer accepted/)).toBeNull();
});

it("shows only the confirmed receipt when the other tab wins", async () => {
  const h = setup(() => {
    h.finish();
    return conflict();
  });
  await h.user.click(await select());
  await h.user.click(submit());
  await screen.findByText(/Answer accepted/);
  expect(screen.queryByRole("radio")).toBeNull();
  expect(screen.queryByText(question.question)).toBeNull();
});

it("keeps case-sensitive choices distinguishable and submits the exact value", async () => {
  const writes: Request[] = [];
  const h = setup(
    ({ request }) => {
      writes.push(request.clone());
      h.finish();
      return json(accepted);
    },
    {
      ...question,
      options: ["json", "JSON", "both", "Both", "markdown", "Markdown"],
    },
  );
  for (const name of ["json", "JSON", "both", "Both", "markdown", "Markdown"])
    expect(await select(name)).toBeVisible();
  await h.user.click(await select("json"));
  await h.user.click(submit());
  await screen.findByText(/Answer accepted/);
  expect(await writes[0]!.json()).toEqual({
    requestId: question.requestId,
    choice: "json",
  });
});

it.each([undefined, "active-author"])(
  "requires a new receipt for a follow-up with held stage %s",
  async (heldStage) => {
    const followUp = {
      ...question,
      requestId: "question-two",
      question: "Which appendix format?",
    };
    const writes: Request[] = [];
    const h = setup(
      ({ request }) => {
        writes.push(request.clone());
        if (writes.length === 1) {
          h.next(followUp);
          return json(accepted);
        }
        const receipt = { ...accepted, requestId: followUp.requestId };
        h.finish(receipt);
        return json(receipt);
      },
      question,
      heldStage,
    );
    await h.user.click(await select());
    await h.user.click(submit());
    await screen.findByText(followUp.question);
    expect(await select()).not.toBeChecked();
    expect(submit()).toBeDisabled();
    await h.user.click(await select("Markdown"));
    await h.user.click(submit());
    await screen.findByText(/Answer accepted/);
    expect(writes).toHaveLength(2);
    const keys = writes.map((req) => req.headers.get("Idempotency-Key"));
    expect(keys.every(Boolean)).toBe(true);
    expect(keys[0]).not.toBe(keys[1]);
    expect(await Promise.all(writes.map((req) => req.json()))).toEqual([
      { requestId: question.requestId, choice: "both" },
      { requestId: followUp.requestId, choice: "markdown" },
    ]);
  },
);
