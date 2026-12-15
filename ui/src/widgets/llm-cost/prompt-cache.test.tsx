import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { PromptCachePanel } from "./prompt-cache";

const value = {
  coverage: "complete" as const,
  calls: "4",
  hits: "1",
  inputTokens: "9007199254740993",
  cachedInputTokens: "9007199254740992",
};

it("keeps exact complements and uses logical calls for hits", () => {
  render(<PromptCachePanel value={value} />);
  expect(screen.getByText("1 uncached")).toBeVisible();
  expect(screen.getByText("9,007,199,254,740,992 cached")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Calls" }));
  expect(screen.getByText("25.0%")).toBeVisible();
  expect(screen.getByText("3 misses")).toBeVisible();
});
it("distinguishes no calls, missing input and a measured zero", () => {
  const { rerender } = render(<PromptCachePanel value={undefined} />);
  expect(screen.queryByRole("region")).toBeNull();
  const miss = { ...value, hits: "0", cachedInputTokens: "0" };
  rerender(<PromptCachePanel value={miss} />);
  expect(screen.getByText("0.0%")).toBeVisible();
  rerender(<PromptCachePanel value={{ ...miss, inputTokens: "0" }} />);
  expect(screen.getByText("No recorded input")).toBeVisible();
  expect(screen.queryByText("0.0%")).toBeNull();
});
