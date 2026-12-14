import { expect, type Page } from "@playwright/test";
// Use the same signed-in browser for fixture setup and UI checks. Never
// synthesize responses, retained links, publication statuses or consent.
export function projectAPI(page: Page) {
  const origin = process.env.CONTRACTOR_UI_E2E_API_URL!;
  return async (
    path: string,
    options: {
      method?: string;
      body?: unknown;
      key?: string;
      type?: string;
      match?: string;
      status?: number;
    } = {},
  ) => {
    const response = await page.evaluate(
      async ({ origin, path, options }) => {
        const headers: Record<string, string> = {};
        if (options.method) {
          const session = await (
            await fetch(origin + "/v1/auth/session", { credentials: "include" })
          ).json();
          headers["X-CSRF-Token"] = session.csrfToken;
        }
        if (options.body !== undefined)
          headers["Content-Type"] = options.type ?? "application/json";
        if (options.key) headers["Idempotency-Key"] = options.key;
        if (options.match === "*") headers["If-None-Match"] = "*";
        else if (options.match)
          headers["If-Match"] = JSON.stringify(options.match);
        const response = await fetch(origin + path, {
          credentials: "include",
          method: options.method ?? "GET",
          headers,
          ...(options.body === undefined
            ? {}
            : {
                body: options.type
                  ? String(options.body)
                  : JSON.stringify(options.body),
              }),
        });
        return { status: response.status, text: await response.text() };
      },
      { origin, path, options },
    );
    expect(response.status, path + " " + response.text.slice(0, 200)).toBe(
      options.status ?? 200,
    );
    return response.text;
  };
}

export async function signInProject(page: Page) {
  await page.goto("/catalog/workflows");
  await page
    .getByLabel("Username")
    .fill(process.env.CONTRACTOR_UI_E2E_USERNAME!);
  await page
    .getByLabel("Password")
    .fill(process.env.CONTRACTOR_UI_E2E_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(
    page.getByRole("navigation", { name: "Primary navigation" }),
  ).toBeVisible();
}
