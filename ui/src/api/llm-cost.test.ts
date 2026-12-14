import { describe, expect, it } from "vitest";
import { getLLMCost } from "./llm-cost";
import { costFixture } from "../test/llm-cost-fixtures";
import { fakeServer } from "../test/fake-server";
import { json } from "../test/responses";
import { testAPI } from "../test/render";

describe("LLM cost API", () => {
  it("keeps exact monetary strings and uses one bounded repeated-ID read", async () => {
    const server = fakeServer({
      "GET /v1/audits/{auditId}/llm-cost": ({ url }) => {
        expect(url.searchParams.getAll("executionId")).toEqual([
          "execution_1",
          "execution_2",
        ]);
        return json(
          costFixture("audit", "audit_research", {
            executions: ["execution_1", "execution_2"].map((executionId) => ({
              executionId,
              runId: null,
              amount: "0.00000625",
              basis: "reported",
              coverage: "complete",
              pending: false,
            })),
          }),
        );
      },
    });
    const { api } = testAPI(server);
    const got = await getLLMCost(api, "audit", "audit_research", undefined, [
      "execution_1",
      "execution_2",
    ]);
    expect(got.executions[0]?.amount).toBe("0.00000625");
    expect(server.sent("GET", "/llm-cost")).toHaveLength(1);
  });
  it("keeps reservations distinct from confirmed usage and rejects invented headroom", async () => {
    const budget = {
      version: 1,
      maxTotalTokens: 22000,
      verificationReserve: 6000,
      spent: "5400",
      held: 2000,
      available: 14600,
      availableForGeneration: 8600,
      uncertain: false,
      overrun: false,
    };
    const read = (extra: object) =>
      getLLMCost(
        testAPI(async () =>
          json({
            ...costFixture("run", "run_1"),
            tokenBudget: { ...budget, ...extra },
          }),
        ).api,
        "run",
        "run_1",
      );
    expect((await read({})).tokenBudget).toEqual(budget);
    await expect(read({ uncertain: true })).rejects.toThrow();
    await expect(
      read({ available: 16600, availableForGeneration: 10600 }),
    ).rejects.toThrow();
    expect(
      (await read({ uncertain: true, available: 0, availableForGeneration: 0 }))
        .tokenBudget?.available,
    ).toBe(0);
  });
  it.each([
    ["foreign scope", { scopeId: "foreign" }],
    ["double counted child", { standaloneAmount: "12.84" }],
    ["impossible coverage", { pricedCalls: "87" }],
    ["unknown shown as zero", { coverage: "unavailable" }],
    ["inconsistent breakdown", { models: [] }],
  ])("rejects %s", async (_, change) => {
    const { api } = testAPI(async () => json({ ...costFixture(), ...change }));
    await expect(
      getLLMCost(api, "audit", "audit_research"),
    ).rejects.toMatchObject({
      detail: "Server returned an inconsistent LLM cost summary",
    });
  });
});
