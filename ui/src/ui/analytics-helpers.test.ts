import { describe, expect, it } from "vitest";
import { dateLabel, period } from "./analytics-helpers";

describe("UTC comparison periods", () => {
  it("rolls dates back across the year boundary", () => {
    expect(dateLabel("2027-01-03", -7)).toBe("27 Dec");
  });
  it("keeps midnight and both elapsed cutoffs in UTC", () => {
    const end = "2026-12-14T03:00:00+03:00";
    expect(period(end, 7)).toBe("8 Dec – 14 Dec · 00:00:00 UTC");
    expect(period(end, 7, true)).toBe("1 Dec – 7 Dec · 00:00:00 UTC");
    expect(period("2026-12-14T01:21:05+03:00", 30)).toBe(
      "14 Nov – 13 Dec · 22:21:05 UTC",
    );
  });
  it("shows only the dates returned by older servers", () => {
    expect(period("2026-12-13", 7)).toBe("7 Dec – 13 Dec UTC");
  });
});
