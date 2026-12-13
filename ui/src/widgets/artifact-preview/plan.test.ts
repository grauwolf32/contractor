import { describe, expect, it } from "vitest";

import { createArtifactPreviewPlan } from "./plan";
import candidates from "../../../../api/testdata/finding-candidates-cases.json";
import memories from "../../../../api/testdata/finding-memory-sources.json";

// LIM-UI-17 in docs/spec/platform/limits.md, pinned here so the module cannot
// move its bound without the specification.
const MAXIMUM_AUTOMATIC_OPENAPI_BYTES = 128 * 1024;

// Pads a document with a YAML comment to exactly `bytes` UTF-8 bytes.
function padded(document: string, bytes: number): string {
  const head = `${document}\n# `;
  return head + "x".repeat(bytes - new TextEncoder().encode(head).length);
}

describe("Artifact preview planning", () => {
  it("renders notes from the shared memory examples", async () => {
    for (const example of memories.cases.filter(
      (value) => value.snapshotValid,
    )) {
      await expect(
        createArtifactPreviewPlan("application/json", example.snapshotJson),
      ).resolves.toMatchObject({
        kind: "retained-evidence",
        document: { title: "Memory snapshot" },
      });
    }
    await expect(
      createArtifactPreviewPlan("application/json", '{"schemaVersion":'),
    ).resolves.toEqual({ kind: "source" });
  });
  it("uses the declared candidate and scanner profiles for both vendor and generic JSON", async () => {
    const batch = candidates.cases[0]!.batch;
    for (const media of [
      "application/json",
      "application/vnd.contractor.finding-candidates+json",
    ]) {
      await expect(
        createArtifactPreviewPlan(media, JSON.stringify(batch)),
      ).resolves.toMatchObject({
        kind: "retained-evidence",
        document: {
          rows: [
            {
              title: batch.candidates[0]!.title,
              location: "GET https://target.test/.git/config",
            },
          ],
        },
      });
    }
    const key = "a".repeat(64);
    const scanner = {
      schema: "contractor.finding.scanner-evidence.v1",
      records: [
        {
          key,
          file: "path.ts",
          startLine: 3,
          endLine: 5,
          text: "<sample>",
          rule: "rule",
        },
      ],
    };
    for (const media of [
      "application/json",
      "application/vnd.contractor.finding-evidence+json",
    ]) {
      await expect(
        createArtifactPreviewPlan(media, JSON.stringify(scanner)),
      ).resolves.toMatchObject({
        kind: "retained-evidence",
        document: { rows: [{ location: "path.ts:3–5", literal: "<sample>" }] },
      });
    }
    for (const bytes of [
      "{",
      JSON.stringify(batch),
      JSON.stringify({
        ...scanner,
        records: [...scanner.records, ...scanner.records],
      }),
    ]) {
      await expect(
        createArtifactPreviewPlan(
          "application/vnd.contractor.finding-evidence+json",
          bytes,
        ),
      ).resolves.toEqual({ kind: "invalid-retained-evidence" });
    }
  });
  it("selects dedicated Markdown and LikeC4 renderers", async () => {
    await expect(
      createArtifactPreviewPlan("text/markdown", "# Report"),
    ).resolves.toEqual({ kind: "markdown" });
    await expect(
      createArtifactPreviewPlan("text/vnd.likec4", "model {}"),
    ).resolves.toEqual({ kind: "likec4" });
  });

  it("selects the colored renderer for unified diffs", async () => {
    await expect(
      createArtifactPreviewPlan(
        "text/x-diff",
        "--- a/report.txt\n+++ b/report.txt\n",
      ),
    ).resolves.toEqual({ kind: "diff" });
  });

  it("detects OpenAPI in generic JSON and YAML media types", async () => {
    await expect(
      createArtifactPreviewPlan(
        "application/json",
        JSON.stringify({ openapi: "3.1.0", info: { title: "API" } }),
      ),
    ).resolves.toMatchObject({
      kind: "openapi",
      document: { openapi: "3.1.0" },
    });
    await expect(
      createArtifactPreviewPlan(
        "application/yaml",
        "swagger: '2.0'\ninfo:\n  title: Legacy API\n",
      ),
    ).resolves.toMatchObject({
      kind: "openapi",
      document: { swagger: "2.0" },
    });
  });

  it("keeps generic or malformed structured data as source", async () => {
    await expect(
      createArtifactPreviewPlan("application/json", '{"result": true}'),
    ).resolves.toEqual({ kind: "source" });
    await expect(
      createArtifactPreviewPlan("application/yaml", "openapi: ["),
    ).resolves.toEqual({ kind: "source" });
  });

  it("leaves an OpenAPI document above LIM-UI-17 unparsed until asked for", async () => {
    const yaml =
      "openapi: 3.1.0\ninfo:\n  title: API\n  version: '1'\npaths: {}";
    const atLimit = padded(yaml, MAXIMUM_AUTOMATIC_OPENAPI_BYTES);
    await expect(
      createArtifactPreviewPlan("application/yaml", atLimit),
    ).resolves.toMatchObject({ kind: "openapi" });
    for (const [mediaType, source] of [
      ["application/yaml", padded(yaml, MAXIMUM_AUTOMATIC_OPENAPI_BYTES + 1)],
      [
        "text/yaml",
        padded("swagger: '2.0'", MAXIMUM_AUTOMATIC_OPENAPI_BYTES + 1),
      ],
      [
        "application/json",
        JSON.stringify({
          info: {
            title: "API",
            description: "x".repeat(MAXIMUM_AUTOMATIC_OPENAPI_BYTES),
          },
          openapi: "3.0.3",
        }),
      ],
    ] as const) {
      await expect(
        createArtifactPreviewPlan(mediaType, source),
      ).resolves.toEqual({
        kind: "openapi-on-request",
      });
    }
    // Large structured data that declares no OpenAPI version stays source,
    // including an "openapi" member below the top level.
    for (const [mediaType, source] of [
      [
        "application/yaml",
        padded("info:\n  openapi: 3.1.0", MAXIMUM_AUTOMATIC_OPENAPI_BYTES + 1),
      ],
      [
        "application/yaml",
        padded("openapi: 4.0.0", MAXIMUM_AUTOMATIC_OPENAPI_BYTES + 1),
      ],
      [
        "application/json",
        JSON.stringify({
          result: { openapi: "3.1.0" },
          padding: "x".repeat(MAXIMUM_AUTOMATIC_OPENAPI_BYTES),
        }),
      ],
    ] as const) {
      await expect(
        createArtifactPreviewPlan(mediaType, source),
      ).resolves.toEqual({
        kind: "source",
      });
    }
  });

  it("removes active resources and external references from OpenAPI", async () => {
    const plan = await createArtifactPreviewPlan(
      "application/yaml",
      [
        "openapi: 3.1.0",
        "info:",
        "  title: Safe API",
        "  x-logo:",
        "    url: https://example.invalid/logo.svg",
        "  description: '![tracking](https://example.invalid/pixel) ![local][asset]'",
        "components:",
        "  schemas:",
        "    Remote:",
        "      $ref: ./remote.yaml#/Remote",
      ].join("\n"),
    );

    expect(plan.kind).toBe("openapi");
    if (plan.kind !== "openapi") {
      throw new Error("expected OpenAPI render plan");
    }
    expect(plan.document).toMatchObject({
      info: {
        title: "Safe API",
        description: "[image omitted: tracking] [image omitted: local]",
      },
      components: {
        schemas: {
          Remote: {
            description: "External reference omitted from inline preview.",
          },
        },
      },
    });
    expect((plan.document.info as Record<string, unknown>)["x-logo"]).toBe(
      undefined,
    );
  });
});
