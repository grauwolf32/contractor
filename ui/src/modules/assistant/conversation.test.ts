import { describe, expect, it } from "vitest";
import { runStatus, stageAttempt } from "../../test/builders-execution";
import {
  blank,
  fileLimit,
  readTurn,
  submission,
  validateFiles,
  workflow,
} from "./conversation";
import { launchIntent } from "./operations";

describe("Assistant requests", () => {
  it("binds only the six most recent accepted replies and the exact selected documents", () => {
    const c = blank("project_a", "Invoice Lab");
    c.turns = Array.from({ length: 32 }, (_, i) => ({
      question: "Question #" + i,
      answer: "Answer #" + i,
      runId: "run_" + i,
    }));
    c.files = [
      {
        name: "notes/doc",
        projectId: c.projectId,
        material: {
          artifact: { namespace: "notes", name: "doc", revision: "r2" },
          mediaType: "text/markdown",
        },
        text: "A short note",
      },
    ];
    const request = submission(c, "Summarize", "message");
    expect(request.body.parameters.scope).toBe("Invoice Lab");
    expect(JSON.parse(request.body.parameters.documents!)).toEqual([
      {
        name: "notes/doc",
        projectId: c.projectId,
        revision: "r2",
        text: "A short note",
      },
    ]);
    const history = JSON.parse(request.body.parameters.history!);
    expect(history).toHaveLength(6);
    expect(history[0].question).toBe("Question #26");
    expect(request.body.labels["assistant.chat"]).toBe(c.id);
    expect(JSON.stringify(request.body.labels)).not.toContain("Summarize");
    expect(submission(c, "Summarize", "message").key).not.toBe(request.key);
    expect(() => validateFiles(c.files, "project_b")).toThrow();
    expect(() => validateFiles(c.files, "")).toThrow();
  });
  it("limits UTF-8 bytes, number of attachments, questions and history", () => {
    const c = blank();
    const f = { name: "a", text: "ж".repeat(fileLimit / 2) };
    validateFiles([f], "");
    expect(() => validateFiles([f, { name: "b", text: "a" }], "")).toThrow();
    expect(() =>
      validateFiles(Array(5).fill({ name: "b", text: "a" }), ""),
    ).toThrow();
    expect(() => submission(c, "a".repeat(4001), "message")).toThrow();
    c.turns = [{ runId: "run_a", question: "old", answer: "x".repeat(13000) }];
    expect(
      submission(c, "ok", "message").body.parameters.history,
    ).toBeUndefined();
  });
  it("uses only a matching accepted reply and never renders a failed response as success", () => {
    const c = blank("p", "P"),
      { body } = submission(c, "Hello", "message");
    const run = runStatus("run_a", {
      ...body,
      workflow,
      projectId: "p",
      attempts: [
        stageAttempt("reply_1", {
          stage: "reply",
          result: {
            apiVersion: "contractor/v1alpha1",
            outcome: "succeeded",
            artifacts: {},
            summary: JSON.stringify({
              answer: "Hello there.",
              calls: [],
              omitted: false,
            }),
          },
        }),
      ],
    });
    expect(readTurn(run, c).answer).toBe("Hello there.");
    expect(readTurn({ ...run, workflow: "assistant-chat@3" }, c).answer).toBe(
      "Hello there.",
    );
    for (const ref of ["assistant-chat@1", "assistant-chat@2"]) {
      const older = structuredClone(run);
      older.workflow = ref;
      older.attempts[0]!.result!.summary = "Saved reply";
      expect(readTurn(older, c).answer).toBe("Saved reply");
    }
    expect(() =>
      readTurn({ ...run, workflow: "assistant-chat@5" }, c),
    ).toThrow();
    for (const state of ["failed", "cancelled", "running"] as const)
      expect(readTurn({ ...run, state }, c).answer).toBeUndefined();
    expect(() => readTurn(run, { ...c, projectId: "other" })).toThrow();
    expect(() => readTurn(run, blank("p", "P"))).toThrow();
    expect(() => readTurn({ ...run, workflow: "other@1" }, c)).toThrow();
  });
  it("recognizes reviewed actions only, never executing arbitrary selectors", () => {
    expect(launchIntent("Запусти обзор проекта")?.selector).toBe(
      "project-discovery@2",
    );
    expect(launchIntent("Compare documents")?.selector).toBe(
      "artifact-text-diff@2",
    );
    expect(launchIntent("/run unknown@1")).toBeNull();
    expect(launchIntent("  Запусти проверку")).toBeNull();
    expect(launchIntent("Run a workflow")).toBeNull();
    expect(launchIntent("Tell me about project overview")).toBeUndefined();
  });
});
