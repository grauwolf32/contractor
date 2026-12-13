import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { formattedJSON } from "./json-display";
import { SourcePreview } from "./source-preview";

describe("JSON document display", () => {
  it("colours tokens without rewriting their spelling or order", async () => {
    const user = userEvent.setup();
    const source =
      String.raw`{"id":9007199254740993,"id":2.50e+12,"label":"a \"quoted\" \u003cimg> <img>","values":[true,null,{},[]]}` +
      "\r\n";
    const { container } = render(<SourcePreview source={source} json />);
    const pre = container.querySelector("pre")!;
    expect(pre.textContent).toBe(source);
    expect(pre.querySelector("img")).toBeNull();
    expect(pre.querySelectorAll(".json-key")).toHaveLength(4);
    expect(pre.querySelector(".json-string")).toHaveTextContent(
      String.raw`\"quoted\"`,
    );
    expect(pre.querySelector(".json-number")).toHaveTextContent(
      "9007199254740993",
    );
    expect(pre.querySelectorAll(".json-literal")).toHaveLength(2);
    const toggle = screen.getByRole("button", { name: "Format JSON" });
    await user.click(toggle);
    expect(pre.textContent).toBe(String.raw`{
  "id": 9007199254740993,
  "id": 2.50e+12,
  "label": "a \"quoted\" \u003cimg> <img>",
  "values": [
    true,
    null,
    {},
    []
  ]
}`);
    await user.click(toggle);
    expect(pre.textContent).toBe(source);
  });

  it("keeps malformed and over-budget documents as plain text", () => {
    const invalid = '{"name": "partial"';
    expect(formattedJSON(invalid)).toBeUndefined();
    expect(formattedJSON(JSON.stringify("語".repeat(45000)))).toBeUndefined();
    expect(formattedJSON("[".repeat(65) + "]".repeat(65))).toBeUndefined();
    expect(formattedJSON(JSON.stringify(Array(4000).fill(0)))).toBeUndefined();
    const { container } = render(<SourcePreview source={invalid} json />);
    expect(container.querySelector("pre")?.textContent).toBe(invalid);
    expect(container.querySelector(".json-key")).toBeNull();
    expect(screen.queryByRole("button", { name: "Format JSON" })).toBeNull();
  });
});
