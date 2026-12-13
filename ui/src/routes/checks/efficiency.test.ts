import { describe, it, expect } from "vitest";
import { average, change } from "./efficiency";
import { shares } from "../../widgets/analytics/filters";
const totals = {
  checks: 2,
  contributors: 0,
  amount: "3.25",
  partial: 0,
  unavailable: 0,
  confirmed: 0,
  reviewed: 0,
  review: 1,
  evidence: 0,
  estimated: 0,
};
describe("Check efficiency", () => {
  it("requires complete prices on both sides and an actual denominator", () => {
    expect(average(totals, 2)).toBe("$1.63");
    expect(average(totals, 0)).toBe("—");
    expect(average({ ...totals, amount: "0" }, 2)).toBe("$0.00");
    expect(average({ ...totals, amount: "0.000000000000000001" }, 2)).toBe(
      "<$0.01",
    );
    for (const partial of [
      { ...totals, partial: 1 },
      { ...totals, unavailable: 1 },
    ]) {
      expect(average(partial, 2)).toBe("—");
      expect(change(totals, partial)).toBeNull();
      expect(change(partial, totals, true)).toBeNull();
    }
    expect(change(totals, { ...totals, amount: "0" })).toBeNull();
    expect(change(totals, { ...totals, checks: 1 }, true)).toBe(-50);
  });
  it("reconciles tenths across complete series without inflating the top groups", () => {
    expect(shares([1, 1, 1])).toEqual(["33.4%", "33.3%", "33.3%"]);
    expect(shares([1n, 2n, 3n], 6n)).toEqual(["16.7%", "33.3%", "50.0%"]);
    expect(shares([2n, 2n], 6n)).toEqual(["33.3%", "33.3%"]);
    expect(shares([0, 0])).toEqual(["—", "—"]);
  });
});
