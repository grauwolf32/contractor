import { describe, expect, it } from "vitest";
import {
  average,
  comparable,
  dateLabel,
  delta,
  money,
  pct,
  units,
} from "./spend-format";

describe("Run spend", () => {
  it("excludes missing and partial prices from Run averages but attributes all priced calls", () => {
    const totals = {
      count: 5,
      partial: 1,
      unavailable: 2,
      amount: "3.000000000000000001",
      completeAmount: "2.5",
      pricedCalls: "6",
    };
    expect(money(average(totals))).toBe("$1.25");
    expect(money(average(totals, true))).toBe("$0.50");
    expect(money(average({ ...totals, count: 3, completeAmount: "0" }))).toBe(
      "—",
    );
    expect(money(average({ ...totals, completeAmount: "0" }))).toBe("$0.00");
  });
  it("preserves small differences and computes shares before display rounding", () => {
    const a = units("10000000000000000.000000000000000001");
    const b = units("10000000000000000");
    expect(delta(a - b)).toBe("+<$0.01");
    expect(delta(b - a)).toBe("−<$0.01");
    expect(pct(units("0.001"), units("0.003"))).toBe("33.3%");
    expect(pct(0n, 0n)).toBe("—");
  });
  it("compares a group only when that group has both periods fully priced", () => {
    const full = {
      count: 1,
      amount: "1",
      completeAmount: "1",
      partial: 0,
      unavailable: 0,
      pricedCalls: "1",
    };
    const partial = { ...full, partial: 1, completeAmount: "0" };
    expect(comparable({ current: full, previous: full })).toBe(true);
    expect(comparable({ current: partial, previous: full })).toBe(false);
    expect(comparable({ current: full, previous: partial })).toBe(false);
  });
  it("compares whole UTC dates across the year boundary", () => {
    expect(dateLabel("2027-01-03", -7)).toBe("27 Dec");
  });
});
