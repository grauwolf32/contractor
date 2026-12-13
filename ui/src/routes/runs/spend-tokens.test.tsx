import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SpendTokens } from "./spend-tokens";

describe("Spend token coverage", () => {
  it("preserves decimal counters and the provider total independently", () => {
    render(
      <SpendTokens
        usage={{
          coverage: "complete",
          inputTokens: "9007199254740993",
          outputTokens: "0",
          totalTokens: "9007199254741001",
        }}
      />,
    );
    expect(screen.getByText("9,007,199,254,740,993")).toBeVisible();
    expect(screen.getByText("0")).toBeVisible();
    expect(screen.getByText("9,007,199,254,741,001")).toBeVisible();
    expect(screen.queryByText("Partial usage")).toBeNull();
  });
  it("keeps a known subtotal while unavailable counts stay blank", () => {
    const { rerender } = render(
      <SpendTokens usage={{ coverage: "partial", inputTokens: "100" }} />,
    );
    expect(screen.getByText("Partial usage")).toBeVisible();
    expect(screen.getByText("100")).toBeVisible();
    expect(screen.getAllByText("—")).toHaveLength(2);
    rerender(<SpendTokens usage={undefined} />);
    expect(screen.getByText("Tokens unavailable")).toBeVisible();
    expect(screen.queryByText("0")).toBeNull();
  });
});
