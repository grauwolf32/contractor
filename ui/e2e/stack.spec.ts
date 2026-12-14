import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

import {
  expect,
  request as playwrightRequest,
  test,
  type APIRequestContext,
  type BrowserContext,
  type Locator,
  type Page,
  type Request,
  type Response,
  type WebSocket,
} from "@playwright/test";

import { exerciseFindingDuplicates } from "./support/finding-duplicates";
import { routeRuntimeConfig } from "./support/mock-api";

interface BrowserEvidence {
  requests: Array<{ method: string; url: string; bodyBase64?: string }>;
  responses: Array<{ status: number; url: string; bodyBase64?: string }>;
  websocketURLs: string[];
  websocketFrames: Array<{ direction: "sent" | "received"; payload: string }>;
  console: string[];
  pageText: string;
  localStorage: Record<string, string>;
  sessionStorage: Record<string, string>;
  indexedDatabases: string[];
  cookies: unknown[];
}

const enabled = process.env.CONTRACTOR_UI_STACK === "1";
test.skip(!enabled, "CONTRACTOR_UI_STACK=1 is required for the real stack");

async function expectNativeResources(card: Locator): Promise<void> {
  // This harness starts Node and the native Python Runtime on the same host.
  // OPS-R73 keeps unsupported hosts explicit, rather than inventing readings.
  const supported = ["linux", "darwin"].includes(process.platform);
  await expect(
    card.getByText(supported ? "available" : "unavailable", { exact: true }),
  ).toBeVisible();
  await expect(card.getByText("requested", { exact: true })).toBeVisible();
  await expect(card.getByText(/Runtime process scope/)).toBeVisible();
  if (!supported) await expect(card).toContainText("unsupported platform");
}

function requiredEnvironment(name: string): string {
  const value = process.env[name];
  if (value === undefined || value === "") {
    throw new Error(`${name} is required`);
  }
  return value;
}

function boundedBase64(value: Buffer, maximum = 64 * 1024): string {
  return value.subarray(0, maximum).toString("base64");
}

function textPayload(value: string | Buffer): string {
  return typeof value === "string"
    ? value.slice(0, 64 * 1024)
    : boundedBase64(value);
}

async function bounded<T>(
  operation: Promise<T>,
  timeoutMilliseconds: number,
  label: string,
): Promise<T> {
  let timeout: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      operation,
      new Promise<never>((_resolve, reject) => {
        timeout = setTimeout(
          () => reject(new Error(`${label} exceeded ${timeoutMilliseconds}ms`)),
          timeoutMilliseconds,
        );
      }),
    ]);
  } finally {
    if (timeout !== undefined) {
      clearTimeout(timeout);
    }
  }
}

function installEvidenceCapture(
  page: Page,
  apiOrigin: string,
  evidence: BrowserEvidence,
): () => Promise<void> {
  const pending = new Set<Promise<void>>();
  const track = (operation: Promise<void>) => {
    pending.add(operation);
    void operation.finally(() => pending.delete(operation));
  };
  const captureRequest = (request: Request) => {
    if (!request.url().startsWith(`${apiOrigin}/v1/`)) {
      return;
    }
    const body = request.postDataBuffer();
    evidence.requests.push({
      method: request.method(),
      url: request.url(),
      ...(body === null ? {} : { bodyBase64: boundedBase64(body) }),
    });
  };
  const captureResponse = async (response: Response) => {
    if (!response.url().startsWith(`${apiOrigin}/v1/`)) {
      return;
    }
    let bodyBase64: string | undefined;
    try {
      bodyBase64 = boundedBase64(
        await bounded(response.body(), 2_000, "response body capture"),
      );
    } catch {
      // A navigation or download may dispose the response before inspection.
    }
    evidence.responses.push({
      status: response.status(),
      url: response.url(),
      ...(bodyBase64 === undefined ? {} : { bodyBase64 }),
    });
  };
  const captureSocket = (socket: WebSocket) => {
    if (!socket.url().startsWith(apiOrigin.replace(/^http/, "ws"))) {
      return;
    }
    evidence.websocketURLs.push(socket.url());
    socket.on("framesent", ({ payload }) =>
      evidence.websocketFrames.push({
        direction: "sent",
        payload: textPayload(payload),
      }),
    );
    socket.on("framereceived", ({ payload }) =>
      evidence.websocketFrames.push({
        direction: "received",
        payload: textPayload(payload),
      }),
    );
  };
  page.on("request", captureRequest);
  page.on("response", (response) => track(captureResponse(response)));
  page.on("websocket", captureSocket);
  page.on("console", (message) =>
    evidence.console.push(message.text().slice(0, 4096)),
  );
  return async () => {
    await Promise.all([...pending]);
  };
}

async function selectOptionContaining(
  select: Locator,
  expected: string,
): Promise<void> {
  const option = select.locator("option").filter({ hasText: expected }).first();
  await expect(option).toHaveCount(1);
  const value = await option.getAttribute("value");
  if (value === null || value === "") {
    throw new Error(`option containing ${expected} has no value`);
  }
  await select.selectOption(value);
}

async function openDetails(details: Locator): Promise<void> {
  if (
    !(await details.evaluate((element: HTMLDetailsElement) => element.open))
  ) {
    await details.locator(":scope > summary").click();
  }
}

function stageAttempt(page: Page, stage: string): Locator {
  return page.locator("details.run-attempt").filter({
    has: page.locator(":scope > summary").getByText(stage, { exact: true }),
  });
}

async function invokeControl(
  client: APIRequestContext,
  controlURL: string,
  token: string,
  action: string,
): Promise<void> {
  const response = await client.post(`${controlURL}/${action}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  expect(response.status(), await response.text()).toBe(204);
}

// Sign out lives in the account menu at the bottom of the rail.
async function openAccountMenu(page: Page): Promise<void> {
  await page
    .getByRole("navigation", { name: "Primary navigation" })
    .getByRole("button", { name: "Account", exact: true })
    .click();
}

async function login(page: Page, username: string, password: string) {
  await page.getByLabel("Username").fill(username);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await openAccountMenu(page);
  const signOut = page.getByRole("button", { name: "Sign out" });
  await expect(signOut).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(signOut).toBeHidden();
}

async function uploadProjectArtifact(
  page: Page,
  shortcut: "Source code ZIP" | "OpenAPI",
  input: {
    namespace: string;
    name: string;
    mediaType: string;
    path?: string;
    payload?: Buffer;
  },
) {
  await page
    .getByRole("navigation", { name: "Project sections" })
    .getByRole("link", { name: "Materials", exact: true })
    .click();
  await page.getByRole("button", { name: "Add material", exact: true }).click();
  await page.getByRole("button", { name: shortcut, exact: true }).click();
  const dialog = page.getByRole("dialog", { name: shortcut });
  if (input.path !== undefined) {
    await dialog.getByLabel("Drop a file here").setInputFiles(input.path);
  } else {
    await dialog.getByLabel("Drop a file here").setInputFiles({
      name: `${input.name}.yaml`,
      mimeType: input.mediaType,
      buffer: input.payload ?? Buffer.from(""),
    });
  }
  await dialog.getByText("Technical details", { exact: true }).click();
  await dialog.getByLabel("Namespace", { exact: true }).fill(input.namespace);
  await dialog.getByLabel("Name", { exact: true }).fill(input.name);
  await dialog.getByLabel("Media type", { exact: true }).fill(input.mediaType);
  await dialog.getByRole("button", { name: "Add material" }).click();
  await expect(
    page.getByRole("link", {
      name: `${input.namespace}/${input.name}`,
      exact: true,
    }),
  ).toBeVisible();
}

async function waitForUI(client: APIRequestContext, baseURL: string) {
  await expect
    .poll(
      async () => {
        try {
          return (await client.get(baseURL)).status();
        } catch {
          return 0;
        }
      },
      { timeout: 20_000 },
    )
    .toBe(200);
}

async function storageEvidence(
  context: BrowserContext,
  page: Page,
): Promise<
  Pick<
    BrowserEvidence,
    | "pageText"
    | "localStorage"
    | "sessionStorage"
    | "indexedDatabases"
    | "cookies"
  >
> {
  const storage = await bounded(
    page.evaluate(async () => {
      const local: Record<string, string> = {};
      const session: Record<string, string> = {};
      for (let index = 0; index < localStorage.length; index += 1) {
        const key = localStorage.key(index);
        if (key !== null) local[key] = localStorage.getItem(key) ?? "";
      }
      for (let index = 0; index < sessionStorage.length; index += 1) {
        const key = sessionStorage.key(index);
        if (key !== null) session[key] = sessionStorage.getItem(key) ?? "";
      }
      const databases =
        typeof indexedDB.databases === "function"
          ? (await indexedDB.databases())
              .map((database) => database.name)
              .filter((name): name is string => name !== undefined)
          : [];
      return {
        pageText: document.body.textContent ?? "",
        localStorage: local,
        sessionStorage: session,
        indexedDatabases: databases,
      };
    }),
    10_000,
    "browser storage capture",
  );
  return { ...storage, cookies: await context.cookies() };
}

// A deep link can name a type beyond the first catalog page. The picker
// selects a suggested row while it waits for the user to request more.
async function reachRequestedCheckType(page: Page) {
  const { pathname, search } = new URL(page.url());
  const picker = page.getByRole("region", { name: "Check types", exact: true });
  const selected = picker.locator('a[aria-current="true"]');
  const partial = picker
    .getByRole("status")
    .filter({ hasText: "Load more check types" });
  const more = picker.getByRole("button", {
    name: "Load more check types",
    exact: true,
  });
  const cursors = new Set<string>();
  await expect(selected).toBeVisible();
  while (await partial.isVisible()) {
    if (cursors.size >= 20)
      throw new Error(
        "Check type lookup exceeded the browser test page budget",
      );
    const [response] = await Promise.all([
      page.waitForResponse((response) => {
        const url = new URL(response.url());
        return (
          response.request().method() === "GET" &&
          url.pathname === "/v1/audit-profiles" &&
          url.searchParams.has("cursor")
        );
      }),
      more.click(),
    ]);
    expect(response.ok()).toBe(true);
    const cursor = new URL(response.url()).searchParams.get("cursor")!;
    if (cursors.has(cursor))
      throw new Error("Check type picker repeated a page");
    cursors.add(cursor);
    await expect(picker.locator('button[aria-busy="true"]')).toHaveCount(0);
    await expect(selected).toBeVisible();
  }
  await expect(selected).toHaveAttribute("href", pathname + search);
}

async function exerciseWorkflowDraft(page: Page, apiURL: string) {
  const name = "studio-verified-copy";
  const source = (
    await readFile(
      path.resolve("../configs/e2e/workflows/streamline_copy.yaml"),
      "utf8",
    )
  )
    .replace("name: streamline-copy", "name: " + name)
    .replace("modelPolicy: worker@1", "modelPolicy: ui-worker@1");
  const invalid = source.replace("artifact_builder@1", "absent-template@1");
  const detail = apiURL + "/v1/workflows/" + name + "/versions/1";
  await page.goto("/catalog/studio");
  await page.getByRole("button", { name: "Import YAML", exact: true }).click();
  await page.getByLabel("Paste YAML").fill(invalid);
  await page.getByRole("button", { name: "Load draft", exact: true }).click();
  const validate = page.getByRole("button", { name: "Validate", exact: true });
  await validate.click();
  await expect(
    page.getByText(/Server check failed.*agents.builder.template/),
  ).toBeVisible();
  await page.getByRole("button", { name: "YAML", exact: true }).click();
  await page.getByLabel("Authored YAML").fill(source);
  await page.getByRole("button", { name: "Apply YAML", exact: true }).click();
  await validate.click();
  await expect(page.getByText(/Server check passed/)).toBeVisible();
  const detailStatus = () =>
    page.evaluate(
      async (url) => (await fetch(url, { credentials: "include" })).status,
      detail,
    );
  expect(await detailStatus()).toBe(404);
  await page.getByRole("button", { name: "Publish", exact: true }).click();
  const link = page.getByRole("link", { name: "Open published version" });
  await expect(link).toBeVisible();
  await link.click();
  await expect(page).toHaveURL(/catalog\/workflows\/studio-verified-copy\/1$/);
  expect(await detailStatus()).toBe(200);
}

test("operates the real single-VM stack without crossing secret boundaries", async ({
  page,
  context,
  request,
}) => {
  const baseURL = requiredEnvironment("CONTRACTOR_UI_E2E_BASE_URL");
  const apiURL = requiredEnvironment("CONTRACTOR_UI_E2E_API_URL");
  const apiDirectURL = requiredEnvironment("CONTRACTOR_UI_E2E_API_DIRECT_URL");
  const uiDirectURL = requiredEnvironment("CONTRACTOR_UI_E2E_UI_DIRECT_URL");
  const controlURL = requiredEnvironment("CONTRACTOR_UI_E2E_CONTROL_URL");
  const controlToken = requiredEnvironment("CONTRACTOR_UI_E2E_CONTROL_TOKEN");
  const username = requiredEnvironment("CONTRACTOR_UI_E2E_USERNAME");
  const password = requiredEnvironment("CONTRACTOR_UI_E2E_PASSWORD");
  const sourceArchive = requiredEnvironment("CONTRACTOR_UI_E2E_SOURCE_ARCHIVE");
  const evidencePath = requiredEnvironment("CONTRACTOR_UI_E2E_EVIDENCE_PATH");
  const screenshotPath = requiredEnvironment(
    "CONTRACTOR_UI_E2E_SCREENSHOT_PATH",
  );
  await mkdir(path.dirname(evidencePath), { recursive: true });

  const evidence: BrowserEvidence = {
    requests: [],
    responses: [],
    websocketURLs: [],
    websocketFrames: [],
    console: [],
    pageText: "",
    localStorage: {},
    sessionStorage: {},
    indexedDatabases: [],
    cookies: [],
  };
  const flushCapture = installEvidenceCapture(page, apiURL, evidence);

  await page.goto("/catalog/workflows");
  await expect(page.getByRole("region", { name: "Sign in" })).toBeVisible();
  await login(page, username, password);

  const apiCookies = await context.cookies([apiURL]);
  expect(apiCookies).toHaveLength(1);
  expect(apiCookies[0]).toMatchObject({
    httpOnly: true,
    secure: true,
    sameSite: "Lax",
  });
  expect(await context.cookies([baseURL])).toHaveLength(0);
  await page.reload();
  await expect(page.getByRole("heading", { name: "Workflows" })).toBeVisible();

  const preflight = await request.fetch(`${apiDirectURL}/v1/runs`, {
    method: "OPTIONS",
    headers: {
      Origin: baseURL,
      "Access-Control-Request-Method": "POST",
      "Access-Control-Request-Headers":
        "content-type, idempotency-key, x-csrf-token",
    },
  });
  expect(preflight.status()).toBe(204);
  expect(preflight.headers()["access-control-allow-origin"]).toBe(baseURL);
  expect(preflight.headers()["access-control-allow-credentials"]).toBe("true");

  const runsBefore = await page.evaluate(async (origin) => {
    const response = await fetch(`${origin}/v1/runs`, {
      credentials: "include",
    });
    return (await response.json()) as { items: unknown[] };
  }, apiURL);
  const missingCSRF = await page.evaluate(async (origin) => {
    const response = await fetch(`${origin}/v1/runs`, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": "application/json",
        "Idempotency-Key": "ui-stack-missing-csrf",
      },
      body: JSON.stringify({ workflow: "artifact-copy@1" }),
    });
    return response.status;
  }, apiURL);
  expect(missingCSRF).toBe(403);
  const runsAfter = await page.evaluate(async (origin) => {
    const response = await fetch(`${origin}/v1/runs`, {
      credentials: "include",
    });
    return (await response.json()) as { items: unknown[] };
  }, apiURL);
  expect(runsAfter.items).toHaveLength(runsBefore.items.length);

  const hostile = await playwrightRequest.newContext({
    ignoreHTTPSErrors: true,
    extraHTTPHeaders: { Origin: "http://127.0.0.99:6553" },
  });
  try {
    const rejected = await hostile.post(
      `${apiDirectURL}/v1/configurations/model-policies`,
      {
        headers: {
          "Content-Type": "application/json",
          "Idempotency-Key": "ui-stack-hostile-origin",
        },
        data: {
          name: "must-not-exist",
          version: "1",
          modelPolicy: { model: "forbidden" },
        },
      },
    );
    expect(rejected.status()).toBe(403);
  } finally {
    await hostile.dispose();
  }

  // Real connected V37 journey: select exact Workflow, fill its missing input,
  // leave and return in the same tab, then submit the retained exact request.
  await page.goto("/catalog/workflows");
  await page.locator('a[href="/catalog/workflows/streamline-copy/1"]').click();
  await page
    .getByRole("button", { name: "Configure Run", exact: true })
    .click();
  const runSetup = page.getByRole("dialog", { name: "Configure Run" });
  await expect(runSetup.locator('[name="artifact-source"]')).toHaveValue("");
  await runSetup.locator('[name="parameter-mode"]').fill("streamline-strict");
  await runSetup
    .getByRole("button", { name: "Upload local file for source" })
    .click();
  const localUpload = page.getByRole("dialog", {
    name: "Upload local file for source",
  });
  await localUpload.getByLabel("Drop a file here").setInputFiles({
    name: "ui-stack-text.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("browser-driven streamline input\n"),
  });
  await localUpload.getByRole("button", { name: "Upload and select" }).click();
  await expect(localUpload).toBeHidden();
  const exactInput = await runSetup
    .locator('[name="artifact-source"]')
    .inputValue();
  expect(exactInput).toMatch(/^inputs\/ui-stack-text@.+/);
  await expect(
    runSetup.getByRole("region", { name: "Input review for source" }),
  ).toContainText("Confirmed");
  await openDetails(
    runSetup
      .locator("details.run-draft-disclosure")
      .filter({ has: page.getByText("Run metadata", { exact: true }) }),
  );
  const labels = {
    purpose: "eval",
    "eval.name": "ui-stack-smoke",
    "eval.id": "ui-stack-eval-01",
    "eval.leg": "a",
  };
  for (const [index, [key, value]] of Object.entries(labels).entries()) {
    await runSetup.getByRole("button", { name: "Add metadata label" }).click();
    await runSetup.getByLabel(`Run metadata label key ${index + 1}`).fill(key);
    await runSetup
      .getByLabel(`Run metadata label value ${index + 1}`)
      .fill(value);
  }
  await runSetup.getByRole("button", { name: "Close Run setup" }).click();
  // The rail has no Files item; the Library's section tabs link to Files.
  await page
    .getByRole("navigation", { name: "Library sections" })
    .getByRole("link", { name: "Files", exact: true })
    .click();
  await expect(page).toHaveURL(/\/artifacts$/);
  await page.goBack();
  await page
    .getByRole("button", { name: "Configure Run", exact: true })
    .click();
  await expect(runSetup.locator('[name="parameter-mode"]')).toHaveValue(
    "streamline-strict",
  );
  await expect(runSetup.locator('[name="artifact-source"]')).toHaveValue(
    exactInput,
  );
  await expect(runSetup.getByLabel("Run metadata label value 3")).toHaveValue(
    "ui-stack-eval-01",
  );
  const createRequest = page.waitForRequest(
    (request) =>
      request.method() === "POST" &&
      new URL(request.url()).pathname === "/v1/runs",
  );
  // Chromium does not always expose fetch(Request) bodies through the
  // request event. Routing exposes the exact bytes before forwarding them.
  let submittedBody: string | null = null;
  await page.route("**/v1/runs", async (route) => {
    if (route.request().method() === "POST") {
      submittedBody = route.request().postData();
    }
    await route.continue();
  });
  await runSetup.getByRole("button", { name: "Start Workflow Run" }).click();
  const submitted = await createRequest;
  const acceptedResponse = await submitted.response();
  expect(acceptedResponse?.status()).toBe(202);
  // request.response() resolves at the headers. Keep the route active until
  // Chromium has received the body consumed by createRun's fetch.
  expect(await acceptedResponse?.finished()).toBeNull();
  expect(submittedBody).not.toBeNull();
  const body = JSON.parse(submittedBody ?? "null");
  const exactSource = body.artifacts.source;
  expect(body).toMatchObject({
    workflow: "streamline-copy@1",
    parameters: { mode: "streamline-strict" },
    labels,
  });
  expect(
    `${exactSource.namespace}/${exactSource.name}@${exactSource.revision}`,
  ).toBe(exactInput);
  expect(submitted.headers()["idempotency-key"]).toMatch(
    /^run-ui-[0-9a-f]{32}$/,
  );
  try {
    await expect(page).toHaveURL(/\/runs\/run_[A-Za-z0-9_-]+$/);
  } catch (error) {
    const submitButton = runSetup.locator('button[type="submit"]');
    console.error("Run navigation after accepted 202", {
      submitLabel: (await submitButton.textContent().catch(() => null))?.trim(),
      submitDisabled: await submitButton.isDisabled().catch(() => null),
      retryVisible: await runSetup
        .getByRole("button", { name: "Retry same request" })
        .isVisible()
        .catch(() => false),
    });
    throw error;
  }
  // Removing a route updates Chromium's interception patterns. Do that only
  // after the lazy Run route has completed navigation.
  await page.unroute("**/v1/runs");
  const streamlineRunID = new URL(page.url()).pathname.split("/").at(-1)!;
  // Replay the same accepted request against the real Server: it must return
  // the existing Run, even while execution is progressing.
  const replay = await page.evaluate(
    async ({ origin, body, key }) => {
      const session = await (
        await fetch(`${origin}/v1/auth/session`, { credentials: "include" })
      ).json();
      const response = await fetch(`${origin}/v1/runs`, {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": session.csrfToken,
          "Idempotency-Key": key,
        },
        body: JSON.stringify(body),
      });
      return { status: response.status, body: await response.json() };
    },
    {
      origin: apiURL,
      body,
      key: submitted.headers()["idempotency-key"]!,
    },
  );
  expect(replay.status).toBe(202);
  expect(replay.body.runId).toBe(streamlineRunID);

  await expect(
    page.getByRole("heading", { name: /STREAMLINE_E2E_GLOBAL/ }),
  ).toBeVisible();
  await expect(page.getByText("STREAMLINE_WORKER_TASK")).toBeVisible();
  await expect(page.getByText("current", { exact: true })).toBeVisible();
  await expect(page.getByText(/Live events: live/)).toBeVisible();

  const rejectedCancel = await page.evaluate(
    async ({ origin, runId }) => {
      const response = await fetch(`${origin}/v1/runs/${runId}/cancel`, {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason: "must not be accepted without CSRF" }),
      });
      return response.status;
    },
    { origin: apiURL, runId: streamlineRunID },
  );
  expect(rejectedCancel).toBe(403);
  const runAfterRejectedCancel = await page.evaluate(
    async ({ origin, runId }) => {
      const response = await fetch(`${origin}/v1/runs/${runId}`, {
        credentials: "include",
      });
      return (await response.json()) as {
        state: string;
        cancellation?: unknown;
      };
    },
    { origin: apiURL, runId: streamlineRunID },
  );
  expect(runAfterRejectedCancel).toMatchObject({ state: "running" });
  expect(runAfterRejectedCancel.cancellation).toBeUndefined();

  await page.getByRole("link", { name: "Operations" }).click();
  await openDetails(page.locator("details.operations-snapshot-record"));
  await expect(page.getByText(/Operations events: live/)).toBeVisible();
  await page.getByRole("link", { name: "Runtime Agents", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Runtime Agents" }),
  ).toBeVisible();
  await expect(
    page.locator("article.runtime-principal-card").first(),
  ).toBeVisible();
  await page.getByRole("link", { name: "Allocations" }).click();
  const allocation = page.locator("details.allocation-card").first();
  await expect(allocation).toBeVisible();
  await allocation.locator("summary").click();
  await expect(allocation.getByText("Safe aggregate metrics")).toBeVisible();
  await expect(
    page.getByRole("button", { name: /force|release|reassign/i }),
  ).toHaveCount(0);

  const socketsBeforeReconnect = evidence.websocketURLs.length;
  await invokeControl(request, controlURL, controlToken, "interrupt-events");
  await expect(page.getByText(/Operations events: reconnecting/)).toBeVisible({
    timeout: 15_000,
  });
  await invokeControl(request, controlURL, controlToken, "resume-events");
  await expect
    .poll(() => evidence.websocketURLs.length, { timeout: 20_000 })
    .toBeGreaterThan(socketsBeforeReconnect);
  await expect(page.getByText(/Operations events: live/)).toBeVisible({
    timeout: 20_000,
  });

  await invokeControl(request, controlURL, controlToken, "restart-ui");
  await waitForUI(request, uiDirectURL);
  await page.reload();
  await expect(page.getByRole("heading", { name: "Operations" })).toBeVisible();
  await invokeControl(request, controlURL, controlToken, "release-worker");

  await page.goto(`/runs/${streamlineRunID}`);
  // Successful Runs lead directly to results; their visible header chip owns
  // the state instead of a repeated triage summary.
  await expect(
    page
      .locator(".ui-detail-header .ui-status-chip")
      .filter({ hasText: /^Succeeded$/ }),
  ).toBeVisible({
    timeout: 45_000,
  });
  // Metadata labels are a Technical details section, collapsed by default.
  const streamlineMetadata = page.locator(".run-metadata-label-panel");
  await openDetails(streamlineMetadata);
  await expect(streamlineMetadata).toContainText("eval.id:ui-stack-eval-01");
  await expect(streamlineMetadata).toContainText("eval.leg:a");
  await expect(streamlineMetadata).toContainText(
    "Labels are fixed at creation",
  );
  await expect(page.locator(".run-runtime-configuration")).toContainText(
    "Runtime infrastructure configuration",
  );
  await page.goto("/runs?view=completed");
  await page.getByRole("button", { name: /Metadata & eval filters/ }).click();
  await page.getByRole("button", { name: "Evaluation", exact: true }).click();
  await page.getByLabel("Eval ID").fill("ui-stack-eval-01");
  await page.getByLabel("Eval leg").fill("a");
  await page.getByRole("button", { name: "Apply eval filters" }).click();
  await expect(page.getByRole("link", { name: streamlineRunID })).toBeVisible();
  await expect(page).toHaveURL(/label=eval.id%3Dui-stack-eval-01/);
  await expect(page).toHaveURL(/label=eval.leg%3Da/);
  await page.goto(`/runs/${streamlineRunID}`);
  // Terminal Runs collapse the heavy attempts section by default.
  await openDetails(page.locator("details#run-attempts"));
  const streamlineAttempt = stageAttempt(page, "copy");
  await expect(streamlineAttempt).toHaveCount(1);
  await openDetails(streamlineAttempt);
  await expect(streamlineAttempt.getByText("Reports complete")).toBeVisible();
  await expect(
    streamlineAttempt.getByRole("heading", {
      name: "Allocation resource observations",
    }),
  ).toBeVisible();
  const resourceAgents = ["builder", "planner_executor"];
  const allocationIDs = new Map<string, string>();
  const runResources = streamlineAttempt.locator(
    "article.allocation-resource-card",
  );
  await expect(runResources).toHaveCount(resourceAgents.length);
  for (const logicalAgent of resourceAgents) {
    const card = runResources.filter({
      has: page.getByText(logicalAgent, { exact: true }),
    });
    await expect(card).toHaveCount(1);
    await expectNativeResources(card);
    const allocationID = await card.locator("header code").innerText();
    expect(allocationID).not.toBe("");
    allocationIDs.set(logicalAgent, allocationID);
  }
  expect(new Set(allocationIDs.values()).size).toBe(resourceAgents.length);

  await page.goto("/operations/performance");
  await expect(
    page.getByRole("heading", { name: "Server performance" }),
  ).toBeVisible();
  await expect(
    page.getByText("Performance collection is disabled."),
  ).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Server CPU" })).toBeVisible();

  await page.goto("/operations/allocations/completed");
  await page.getByLabel("Run ID (optional)").fill(streamlineRunID);
  await page.getByRole("button", { name: "Apply filter" }).click();
  const retainedRows = page.locator(".ops-completed-row");
  await expect(retainedRows).toHaveCount(resourceAgents.length);
  for (const [logicalAgent, allocationID] of allocationIDs) {
    const row = retainedRows.filter({
      has: page.getByText(logicalAgent, { exact: true }),
    });
    await expect(row).toHaveCount(1);
    const name = `Metrics for ${allocationID}`;
    await row.getByRole("button", { name, exact: true }).click();
    const card = row
      .getByRole("region", { name, exact: true })
      .locator("article.allocation-resource-card");
    await expect(card).toHaveCount(1);
    await expectNativeResources(card);
  }

  await page.goto(`/runs/${streamlineRunID}`);
  const streamlineOutput = page
    .locator(".run-result-card")
    .filter({ hasText: "outputs/result@" });
  await streamlineOutput.getByRole("button", { name: "Preview" }).click();
  await expect(
    streamlineOutput.locator(".run-output-preview-body"),
  ).toContainText("browser-driven streamline input");
  await streamlineOutput
    .getByRole("link", { name: /^Open outputs\/result@/ })
    .click();
  const streamlineDownloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download this revision" }).click();
  const streamlineDownload = await streamlineDownloadPromise;
  expect((await readFile(await streamlineDownload.path())).toString()).toBe(
    "browser-driven streamline input\n",
  );

  await page.goto(`/runs/${streamlineRunID}`);
  await page.getByRole("button", { name: "Configure another Run" }).click();
  await expect(page).toHaveURL(
    /\/catalog\/workflows\/streamline-copy\/1#workflow-run-setup$/,
  );
  await expect(runSetup.locator('[name="parameter-mode"]')).toHaveValue(
    "streamline-strict",
  );
  await expect(runSetup.locator('[name="artifact-source"]')).toHaveValue(
    exactInput,
  );
  await expect(
    runSetup.getByRole("button", { name: "Start Workflow Run" }),
  ).toBeDisabled();
  await expect(
    runSetup.getByRole("button", { name: "Confirm input for source" }),
  ).toBeVisible();
  await runSetup.getByRole("button", { name: "Close Run setup" }).click();

  await page.goto("/projects");
  await page.getByRole("button", { name: "New project" }).first().click();
  const projectForm = page.getByRole("dialog", { name: "New project" });
  await projectForm
    .getByLabel("Name", { exact: true })
    .fill("UI Stack Workspace");
  await projectForm
    .getByLabel("Description", { exact: true })
    .fill("Production browser Project workflow fixture");
  await projectForm.getByRole("button", { name: "Create project" }).click();
  await expect(page).toHaveURL(/\/projects\/project_[A-Za-z0-9_-]+$/);
  await expect(
    page.getByRole("heading", { name: "UI Stack Workspace" }),
  ).toBeVisible();
  const projectURL = page.url();

  await uploadProjectArtifact(page, "Source code ZIP", {
    namespace: "sources",
    name: "ui-stack-source",
    mediaType: "application/zip",
    path: sourceArchive,
  });
  await uploadProjectArtifact(page, "OpenAPI", {
    namespace: "openapi",
    name: "ui-stack-openapi-seed",
    mediaType: "application/yaml",
    payload: Buffer.from(
      "openapi: 3.0.3\ninfo:\n  title: UI Stack\n  version: 1.0.0\npaths: {}\n",
    ),
  });

  await page
    .getByRole("navigation", { name: "Project sections" })
    .getByRole("link", { name: "Workflows", exact: true })
    .click();
  await page
    .getByRole("button", { name: "All workflows", exact: true })
    .click();
  await page
    .getByLabel("Version of openapi-from-workspace", { exact: true })
    .selectOption("1.1");
  await expect(
    page.getByLabel("Version of openapi-from-workspace", { exact: true }),
  ).toHaveValue("1.1");
  await page
    .getByRole("button", { name: "Configure openapi-from-workspace@1.1" })
    .click();
  const workflowDialog = page.getByRole("dialog", {
    name: "Configure Run",
  });
  await expect(
    workflowDialog.locator(".workflow-drawer-heading code"),
  ).toHaveText("openapi-from-workspace@1.1");
  await workflowDialog
    .getByRole("button", { name: "Confirm input for source" })
    .click();
  await workflowDialog
    .getByRole("button", { name: /Show additional materials/ })
    .click();
  const baseline = workflowDialog.locator('[name="artifact-existing_openapi"]');
  await expect(baseline).toHaveValue("");
  const seed = await baseline
    .getByRole("option", { name: /openapi\/ui-stack-openapi-seed@/ })
    .getAttribute("value");
  if (!seed) throw new Error("Missing OpenAPI seed revision");
  await baseline.selectOption(seed);
  await expect(baseline).toHaveValue(seed);
  await openDetails(
    workflowDialog.locator("details.workflow-optional-parameters"),
  );
  await workflowDialog.getByLabel("Include optional objective").check();
  await workflowDialog
    .locator('[name="parameter-objective"]')
    .fill("Model the browser fixture API and trust boundary");
  await workflowDialog
    .getByRole("button", { name: "Start Project Workflow Run" })
    .click();
  await expect(page).toHaveURL(/\/runs\/run_[A-Za-z0-9_-]+$/);
  const openAPIRunID = new URL(page.url()).pathname.split("/").at(-1)!;
  await page.getByRole("link", { name: "Runs", exact: true }).click();
  await expect(page.getByRole("link", { name: openAPIRunID })).toBeVisible();
  await page.goto(`/runs/${openAPIRunID}`);
  try {
    await expect(
      page
        .locator(".ui-detail-header .ui-status-chip")
        .filter({ hasText: /^Succeeded$/ }),
    ).toBeVisible({
      timeout: 180_000,
    });
  } catch (error) {
    const diagnostics = await page.evaluate(
      async ({ origin, runId }) =>
        await Promise.all(
          [
            `/v1/runs/${runId}`,
            "/v1/operations/snapshot",
            "/v1/operations/runtime-agent-principals?limit=50",
          ].map(async (path) =>
            (
              await fetch(`${origin}${path}`, {
                credentials: "include",
              })
            ).json(),
          ),
        ),
      { origin: apiURL, runId: openAPIRunID },
    );
    throw new Error(
      `${String(error)}\nOpenAPI diagnostics: ${JSON.stringify(diagnostics)}`,
      { cause: error },
    );
  }
  await expect(
    page.locator(".run-metadata").getByText("openapi-from-workspace@1.1", {
      exact: true,
    }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await openDetails(page.locator("details#run-attempts"));
  const validationAttempt = stageAttempt(page, "openapi_validate");
  await expect(validationAttempt).toHaveCount(1);
  await openDetails(validationAttempt);
  await expect(
    validationAttempt
      .locator(":scope > summary")
      .getByText("openapi_validate", { exact: true }),
  ).toBeVisible();
  const openAPIOutput = page
    .locator(".run-result-card")
    .filter({ hasText: "outputs/openapi@" });
  await openAPIOutput
    .getByRole("link", { name: /^Open outputs\/openapi@/ })
    .click();
  const openAPIDownloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download this revision" }).click();
  const openAPIDownload = await openAPIDownloadPromise;
  const openAPIBytes = await readFile(await openAPIDownload.path());
  expect(openAPIBytes.toString()).toContain("/widgets/{widget_id}");
  expect(openAPIRunID).toMatch(/^run_/);

  await page.goto(`${projectURL}/artifacts`);
  await expect(
    page.getByRole("link", { name: "outputs/openapi", exact: true }),
  ).toBeVisible();
  await page
    .getByRole("navigation", { name: "Project sections" })
    .getByRole("link", { name: "Workflows", exact: true })
    .click();
  await page
    .getByRole("button", { name: "All workflows", exact: true })
    .click();
  await page
    .getByLabel("Version of openapi-from-workspace", { exact: true })
    .selectOption("1.1");
  await expect(
    page.getByRole("button", { name: "Run again openapi-from-workspace@1.1" }),
  ).toBeVisible();

  await page.goto("/operations/configurations");
  const workerRow = page
    .locator("details.ops-resource-row")
    .filter({ has: page.getByText("worker@1", { exact: true }) });
  await openDetails(workerRow);
  await workerRow.getByRole("link", { name: "Inspect / clone" }).click();
  await page.getByRole("button", { name: "Clone to new version" }).click();
  await page.getByLabel("New version").fill("ui-stack-1");
  await page.getByRole("button", { name: "Publish version" }).click();
  await expect(page.getByText("Published worker@ui-stack-1")).toBeVisible();

  await exerciseWorkflowDraft(page, apiURL);

  await exerciseFindingDuplicates(
    page,
    request,
    apiURL,
    controlURL,
    controlToken,
  );

  await page.goto("/operations/configurations");
  await expect(page.getByText("must-not-exist@1", { exact: true })).toHaveCount(
    0,
  );
  await page.getByRole("link", { name: "Credentials" }).click();
  await page
    .getByRole("button", { name: "Create LLM credential", exact: true })
    .click();
  const credentialForm = page.locator("form.credential-create-form");
  await credentialForm.getByLabel("Credential ID").fill("ui-stack-key");
  await openDetails(credentialForm.locator("details.optional-settings"));
  await credentialForm
    .getByLabel("Safe label (optional)")
    .fill("Browser E2E key");
  await selectOptionContaining(
    credentialForm.getByLabel("Managed LLM Gateway"),
    "local-litellm@1",
  );
  await credentialForm.getByLabel(/Maximum spend/).fill("3.5");
  await credentialForm.getByLabel(/Budget reset/).fill("1d");
  await credentialForm.getByLabel(/TPM limit/).fill("1000");
  await credentialForm.getByLabel(/RPM limit/).fill("20");
  await credentialForm.getByLabel(/Parallel requests/).fill("2");
  await credentialForm
    .getByLabel(/^worker@1 ·/)
    .first()
    .check();
  await credentialForm
    .getByRole("button", { name: "Create active credential" })
    .click();
  await expect(
    page.getByRole("heading", { name: "ui-stack-key" }),
  ).toBeVisible();
  await expect(page.getByText("3.5", { exact: true })).toBeVisible();
  await invokeControl(
    request,
    controlURL,
    controlToken,
    "check-credential-storage",
  );
  const rejectedCredentialDelete = await page.evaluate(async (origin) => {
    const response = await fetch(
      `${origin}/v1/operations/credentials/ui-stack-key`,
      {
        method: "DELETE",
        credentials: "include",
        headers: { "Idempotency-Key": "ui-stack-delete-without-csrf" },
      },
    );
    return response.status;
  }, apiURL);
  expect(rejectedCredentialDelete).toBe(403);
  const credentialAfterRejectedDelete = await page.evaluate(async (origin) => {
    return (
      await fetch(`${origin}/v1/operations/credentials/ui-stack-key`, {
        credentials: "include",
      })
    ).status;
  }, apiURL);
  expect(credentialAfterRejectedDelete).toBe(200);
  await page.getByLabel(/I understand/).check();
  await page
    .getByRole("button", { name: "Delete from LiteLLM and Contractor" })
    .click();
  await expect(
    page.getByRole("heading", { name: "Managed LLM credentials" }),
  ).toBeVisible();
  await expect(page.getByText("ui-stack-key", { exact: true })).toHaveCount(0);

  await page.goto("/operations/configuration");
  await expect(
    page.getByRole("heading", { name: "Runtime configuration", exact: true }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Add Runtime credential", exact: true })
    .click();
  const runtimeCredentialForm = page.locator("form.runtime-credential-form");
  await runtimeCredentialForm
    .getByLabel("Runtime credential ID")
    .fill("ui-stack-otel");
  await runtimeCredentialForm
    .getByLabel(/Header value/)
    .fill("Bearer browser-write-only-value");
  await runtimeCredentialForm
    .getByRole("button", { name: "Create active Runtime credential" })
    .click();
  await expect(
    runtimeCredentialForm.getByText(/Created safe metadata/),
  ).toBeVisible();
  await expect(runtimeCredentialForm.getByLabel(/Header value/)).toHaveValue(
    "",
  );
  await expect(page.getByText("Bearer browser-write-only-value")).toHaveCount(
    0,
  );

  await page
    .getByRole("button", { name: "Close Runtime credential form" })
    .click();
  await page
    .getByRole("button", { name: "Publish RuntimeConfig", exact: true })
    .click();
  await page.getByLabel("RuntimeConfig name").fill("ui-stack-debug");
  const workerTelemetry = page.getByRole("group", {
    name: /Worker telemetry/,
  });
  await workerTelemetry
    .getByRole("checkbox", { name: /^Worker telemetry/ })
    .check();
  await workerTelemetry
    .getByLabel("OTLP traces endpoint")
    .fill("http://127.0.0.1:9/v1/traces");
  await workerTelemetry
    .getByLabel("Runtime credential ID (optional)")
    .fill("ui-stack-otel");
  await page.getByRole("button", { name: "Publish RuntimeConfig" }).click();
  await expect(page.getByText(/Published ui-stack-debug@1/)).toBeVisible();
  await page.getByRole("button", { name: "Close RuntimeConfig form" }).click();
  await page
    .locator(".ops-resource-row")
    .filter({
      has: page
        .locator("summary")
        .getByText("ui-stack-debug@1", { exact: true }),
    })
    .locator("summary")
    .click();
  await page
    .getByRole("button", { name: "Manage bindings for ui-stack-debug@1" })
    .click();
  const runtimeLabelForm = page.locator("form.runtime-label-create");
  await runtimeLabelForm.getByLabel("New label").fill("ui-stack-debug");
  await selectOptionContaining(
    runtimeLabelForm.getByLabel("RuntimeConfig"),
    "ui-stack-debug@1",
  );
  await runtimeLabelForm
    .getByRole("button", { name: "Create binding" })
    .click();
  await expect(
    page
      .locator("article.runtime-binding-card > header")
      .getByText("ui-stack-debug", { exact: true }),
  ).toBeVisible();

  await page.getByRole("button", { name: "Close Runtime bindings" }).click();
  await page.goto("/operations/runtime-agents");
  const principal = page.locator("article.runtime-principal-card").first();
  await expect(principal).toBeVisible();
  await principal.locator(".ops-agent-disclosure > summary").click();
  await principal.getByRole("button", { name: "Edit labels" }).click();
  const agentLabels = page.getByRole("dialog", { name: "Edit Agent labels" });
  await expect(agentLabels.getByText(/future allocations/)).toBeVisible();
  await agentLabels.getByLabel(/ui-stack-debug/).check();
  await agentLabels.getByRole("button", { name: "Save labels" }).click();
  await expect(agentLabels).toBeHidden();
  await expect(principal.locator(".runtime-agent-label-chips")).toContainText(
    "ui-stack-debug",
  );

  await page.goto("/operations");
  const generationBefore = await page
    .locator(".operations-snapshot-record code")
    .first()
    .textContent();
  await invokeControl(request, controlURL, controlToken, "restart-server");
  await page.reload();
  await expect(page.getByRole("region", { name: "Sign in" })).toBeVisible();
  await login(page, username, password);
  await page.goto("/operations");
  const generationAfter = await page
    .locator(".operations-snapshot-record code")
    .first()
    .textContent();
  expect(generationAfter).not.toBe(generationBefore);

  await openAccountMenu(page);
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("region", { name: "Sign in" })).toBeVisible();
  expect(await context.cookies([apiURL])).toHaveLength(0);

  const incompatible = await context.newPage();
  await routeRuntimeConfig(incompatible, apiURL, ["contractor.public.v2"]);
  await incompatible.goto(baseURL);
  await expect(
    incompatible.getByRole("heading", {
      name: "UI runtime configuration is invalid",
    }),
  ).toBeVisible();
  await incompatible.close();

  await page.screenshot({ path: screenshotPath, fullPage: true });
  Object.assign(evidence, await storageEvidence(context, page));
  await flushCapture();
  await writeFile(evidencePath, JSON.stringify(evidence, null, 2), {
    mode: 0o600,
  });
});

// The direct URL form creates an ordinary Project Audit through the real API.
test("widget: launches a Web scan Audit with custom project rules through the real API", async ({
  page,
}) => {
  const apiURL = requiredEnvironment("CONTRACTOR_UI_E2E_API_URL");
  await page.goto("/checks/new?type=web-scan");
  await login(
    page,
    requiredEnvironment("CONTRACTOR_UI_E2E_USERNAME"),
    requiredEnvironment("CONTRACTOR_UI_E2E_PASSWORD"),
  );
  const projectId = await page.evaluate(async (origin) => {
    const session = (await (
      await fetch(`${origin}/v1/auth/session`, { credentials: "include" })
    ).json()) as { csrfToken: string };
    const defaultBinding = await fetch(
      `${origin}/v1/operations/runtime-labels/default`,
      { credentials: "include" },
    );
    if (defaultBinding.status !== 200)
      throw new Error(
        `Could not read default Runtime configuration: ${defaultBinding.status}`,
      );
    const binding = (await defaultBinding.json()) as { config: unknown };
    const configSelection = await fetch(
      `${origin}/v1/operations/runtime-labels/webscan-test`,
      {
        method: "PUT",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": session.csrfToken,
          "Idempotency-Key": crypto.randomUUID(),
          "If-None-Match": "*",
        },
        body: JSON.stringify({ config: binding.config }),
      },
    );
    if (configSelection.status !== 201)
      throw new Error(
        `Could not bind Web scan Runtime configuration: ${configSelection.status}`,
      );
    const response = await fetch(`${origin}/v1/projects`, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": session.csrfToken,
        "Idempotency-Key": crypto.randomUUID(),
      },
      body: JSON.stringify({
        kind: "project",
        name: "Web scan Project",
        activeChecks: "automatic",
      }),
    });
    if (response.status !== 201)
      throw new Error(`Could not create test Project: ${response.status}`);
    const body = (await response.json()) as { projectId: string };
    const policy = await fetch(
      `${origin}/v1/projects/${body.projectId}/artifacts/fixture/engagement`,
      {
        method: "PUT",
        credentials: "include",
        headers: {
          "X-CSRF-Token": session.csrfToken,
          "Idempotency-Key": crypto.randomUUID(),
          "If-None-Match": "*",
          "Content-Type": "application/vnd.contractor.engagement+json",
        },
        body: JSON.stringify({
          schema: "contractor.engagement.v1",
          egress: {
            routes: [
              {
                origin: "http://127.0.0.1:1",
                methods: ["GET"],
                pathPrefixes: ["/"],
                addressRanges: ["127.0.0.0/8"],
              },
            ],
            exclusions: [],
          },
          identities: [
            {
              id: "anonymous",
              kind: "anonymous",
              origins: ["http://127.0.0.1:1"],
            },
          ],
        }),
      },
    );
    if (policy.status !== 201)
      throw new Error(`Could not create engagement: ${policy.status}`);
    return body.projectId;
  }, apiURL);
  await page.goto(`/checks/new?project=${projectId}&type=web-scan`);
  await reachRequestedCheckType(page);
  await page
    .getByLabel("Target URL", { exact: false })
    .fill("http://127.0.0.1:1/");
  await page.getByRole("radio", { name: /Custom Nuclei rules/ }).check();
  await page.getByLabel("Upload Nuclei rules").setInputFiles({
    name: "project-rule.yaml",
    mimeType: "application/yaml",
    buffer: Buffer.from(
      "id: project-rule\ninfo:\n  name: Project fixture\n  author: contractor\n  severity: info\nhttp:\n  - method: GET\n    path:\n      - '{{BaseURL}}/'\n",
    ),
  });
  await page.getByText("Advanced options", { exact: true }).click();
  await page.getByRole("button", { name: "+ cloud", exact: true }).click();
  await page.getByLabel("Label value 1").fill("aws");
  const options = page
    .locator("details.start-advanced")
    .filter({ hasText: "Labels, version and check limits." });
  await options.getByText("Technical details", { exact: true }).click();
  await page.getByLabel("Runtime configuration labels").fill("webscan-test");
  await page.getByLabel("Time limit", { exact: true }).selectOption("604800");
  const creation = page.waitForResponse(
    (response) =>
      response.url() === `${apiURL}/v1/projects/${projectId}/audits` &&
      response.request().method() === "POST",
  );
  const starting = page.waitForResponse(
    (response) =>
      response.url().startsWith(`${apiURL}/v1/audits/`) &&
      response.url().endsWith("/start") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Start check", exact: true }).click();
  const response = await creation;
  expect(response.status()).toBe(201);
  const audit = (await response.json()) as {
    auditId: string;
    profile: { name: string };
    inputs: Record<string, { ref: { namespace: string } }>;
    labels: Record<string, string>;
    runtimeLabels: string[];
  };
  expect(audit.profile.name).toBe("web-scan");
  expect(audit.labels).toEqual({ cloud: "aws" });
  expect(audit.runtimeLabels).toEqual(["webscan-test"]);
  expect(Object.keys(audit.inputs).sort()).toEqual([
    "engagement",
    "rulepack",
    "target",
  ]);
  expect(audit.inputs.rulepack?.ref.namespace).toBe("scan-inputs");
  const started = await starting;
  expect(started.status()).toBe(200);
  const startedBody = await started.json();
  // Exact submitted seconds are checked by the client regression; this gate
  // verifies persisted admission without comparing independent wall clocks.
  expect(startedBody.audit.deadlineAt).toEqual(expect.any(String));
  expect(startedBody.audit.baseline.labels).toEqual({ cloud: "aws" });
  expect(startedBody.audit.baseline.runtimeLabels).toEqual(["webscan-test"]);
  await expect(page).toHaveURL(
    new RegExp(`/projects/${projectId}/audits/${audit.auditId}$`),
  );
});
