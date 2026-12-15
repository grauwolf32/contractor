import { expect, test, type Locator } from "@playwright/test";

export async function expectScopeButtons(
  panel: Locator,
  selected: "All" | "Projects" | "Evals",
) {
  const group = panel.getByRole("group", { name: "Run scope" });
  const buttons = group.getByRole("button");
  await expect(buttons).toHaveText(["All", "Projects", "Evals"]);
  await expect(group.getByRole("button", { pressed: true })).toHaveText(
    selected,
  );
  // aria-pressed changes before the selection colors finish transitioning.
  await group.evaluate(async (node) => {
    await Promise.allSettled(
      node
        .getAnimations({ subtree: true })
        .map((animation) => animation.finished),
    );
  });
  const options = await buttons.evaluateAll((nodes) =>
    nodes.map((node) => {
      const css = getComputedStyle(node);
      return {
        active: node.getAttribute("aria-pressed") === "true",
        fill: css.backgroundColor,
        padding: Math.min(
          parseFloat(css.paddingLeft),
          parseFloat(css.paddingRight),
        ),
        height: node.getBoundingClientRect().height,
      };
    }),
  );
  const active = options.find((item) => item.active)!;
  for (const option of options) {
    expect(option.padding).toBeGreaterThanOrEqual(8);
    expect(option.height).toBeGreaterThanOrEqual(28);
    if (!option.active) expect(option.fill).not.toBe(active.fill);
  }
  expect(
    await group.evaluate((node) => node.scrollWidth - node.clientWidth),
  ).toBeLessThanOrEqual(1);
  return (await group.boundingBox())!;
}

export async function expectRunScope(
  panel: Locator,
  selected: "All" | "Projects" | "Evals",
) {
  const scope = await expectScopeButtons(panel, selected);
  const width = panel.page().viewportSize()?.width;
  await panel
    .locator("h2")
    .first()
    .locator("..")
    .screenshot({
      animations: "disabled",
      path: test.info().outputPath(`scope-${selected}-${width}.png`),
    });
  for (const name of ["Project", "Period"]) {
    const select = (await panel
      .getByRole("combobox", { name, exact: true })
      .boundingBox())!;
    expect(select.x + select.width).toBeLessThanOrEqual(width! + 1);
    expect(
      select.x >= scope.x + scope.width || select.y >= scope.y + scope.height,
    ).toBe(true);
  }
}
