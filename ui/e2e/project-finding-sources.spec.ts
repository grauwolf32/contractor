import { expect, test } from "@playwright/test";
import {
  artifactMetadata,
  DIGEST,
  finding,
  findingSource,
  findingSourcePreview,
  project,
} from "../src/test/builders";
import {
  findingCheckPolicy,
  findingCheckWorkflow,
} from "../src/test/finding-check-fixtures";
import { ownerListResponse } from "../src/test/owner-lists";
import {
  fulfillJSON,
  fulfillContent,
  fulfillEmptyPageOrNotFound,
  mockAPI,
} from "./support/mock-api";

for (const width of [390, 1440]) {
  for (const theme of ["light", "dark", "black"]) {
    test(`canonical Finding retains independent sources at ${width}px in ${theme}`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 1000 });
      await page.addInitScript(
        (theme) => localStorage.setItem("contractor.theme", theme),
        theme,
      );
      const current = finding(
        "project_shared",
        "finding_shared",
        {},
        { title: "One retained problem" },
      );
      const first = findingSource(current);
      const second = findingSource(
        current,
        {
          receiptId: "source_second",
          proposalId: "proposal_second",
          origin: {
            ...first.origin,
            runId: "run_second",
            audit: {
              auditId: "audit_second",
              executionId: "execution_second",
              taskId: "task_second",
              hypothesis: { id: "hypothesis_original", revision: 7 },
              hypothesisSnapshot: {
                ...first.projectProposal!,
                ref: {
                  namespace: "finding-materials",
                  name: "source-assertion",
                  revision: "assertion-r7",
                },
                mediaType: "application/json",
                sizeBytes: 512,
              },
            },
            workflow: { ...first.origin.workflow, name: "independent-check" },
          },
        },
        { description: "Independent result from the second check" },
      );
      const data = {
        projects: [
          project(current.projectId, {
            httpTarget: { url: "https://target.test/" },
          }),
        ],
        audits: [],
        findings: [current],
      };
      const historyRef = {
        namespace: "finding-history",
        name: "completed-check",
        revision: "ack-r1",
      };
      const exact = (name: string, mediaType: string) => ({
        ref: { namespace: "finding-materials", name, revision: "rev-1" },
        mediaType,
        digest: DIGEST,
        sizeBytes: 128,
      });
      const body = JSON.stringify({
        schema: "contractor.finding.source-history.v1",
        kind: "direct-verification",
        receiptId: first.receiptId,
        original: {
          auditId: "audit_original",
          recordId: "assessment_original",
          semanticAssessment: "inconclusive",
        },
        materials: {
          result: exact(
            "observation",
            "application/vnd.contractor.audit.direct-verifications+json",
          ),
          contract: exact(
            "contract",
            "application/vnd.contractor.audit.direct-verification-contract+json",
          ),
        },
      });
      const metadata = artifactMetadata(historyRef.namespace, historyRef.name, {
        artifact: historyRef,
        frozen: true,
        mediaType: "application/json",
        size: body.length,
      });
      const reads: string[] = [];
      const records: ReturnType<typeof artifactMetadata>[] = [];
      let historyReads = 0;
      await mockAPI(page, async (route, request, url) => {
        expect(request.method()).toBe("GET");
        if (url.pathname === "/v1/workflows/finding-http-validation/versions/1")
          return fulfillJSON(route, findingCheckWorkflow());
        if (
          url.pathname === "/v1/configurations/model-policies/worker/versions/1"
        )
          return fulfillJSON(route, findingCheckPolicy);
        const detail = `/v1/projects/${current.projectId}/artifacts/${historyRef.namespace}/${historyRef.name}`;
        if (url.pathname === detail || url.pathname === detail + "/metadata") {
          expect(url.searchParams.get("revision")).toBe(historyRef.revision);
          return url.pathname === detail
            ? fulfillContent(route, body, "application/json")
            : fulfillJSON(route, metadata);
        }
        const owner = ownerListResponse(url, data);
        if (owner !== undefined) return fulfillJSON(route, await owner.json());
        if (url.pathname === "/v1/projects")
          return fulfillJSON(route, {
            items: data.projects,
            page: { hasMore: false },
          });
        if (url.pathname === `/v1/projects/${current.projectId}`)
          return fulfillJSON(route, data.projects[0], 200, { ETag: '"1"' });
        if (
          url.pathname ===
          `/v1/projects/${current.projectId}/findings/${current.findingId}`
        )
          return fulfillJSON(route, current, 200, { ETag: '"1"' });
        if (
          url.pathname ===
            `/v1/projects/${current.projectId}/finding-sources` &&
          url.searchParams.get("findingId") === current.findingId
        ) {
          reads.push(url.toString());
          return fulfillJSON(route, {
            items: [
              findingSourcePreview(
                url.searchParams.has("cursor") ? second : first,
              ),
            ],
            projectRevision: 1,
            page: url.searchParams.has("cursor")
              ? { hasMore: false }
              : { hasMore: true, nextCursor: "source-page-2" },
          });
        }
        const source = [first, second].find(
          (source) =>
            url.pathname ===
            `/v1/projects/${current.projectId}/finding-sources/${source.receiptId}`,
        );
        if (source !== undefined) return fulfillJSON(route, source);
        if (url.pathname.endsWith("/history")) {
          historyReads++;
          return fulfillJSON(route, {
            items: url.pathname.endsWith(`/${first.receiptId}/history`)
              ? records
              : [],
            projectRevision: 1,
            page: { hasMore: false },
          });
        }
        return fulfillEmptyPageOrNotFound(route);
      });
      await page.goto(`/issues/${current.projectId}/${current.findingId}`);
      await expect(
        page.getByRole("heading", { name: current.title, exact: true }),
      ).toBeVisible();
      expect(reads).toEqual([]);
      await page.getByRole("button", { name: "View check history" }).click();
      await expect(page.getByRole("tab", { name: "History" })).toBeFocused();
      const sources = page.getByRole("region", { name: "Independent sources" });
      await expect(
        sources.getByRole("button", { name: "More sources" }),
      ).toBeVisible();
      expect(reads).toHaveLength(1);
      await sources.getByRole("button", { name: "More sources" }).click();
      const sourceChoice = sources.getByRole("button", {
        name: /independent-check/,
      });
      expect(
        await sourceChoice.evaluate((button) => {
          const bounds = button.getBoundingClientRect();
          return Array.from(button.children).every((child) => {
            const row = child.getBoundingClientRect();
            return row.top >= bounds.top && row.bottom <= bounds.bottom;
          });
        }),
      ).toBe(true);
      await sourceChoice.click();
      await expect(
        sources.getByText("Independent result from the second check", {
          exact: true,
        }),
      ).toBeVisible();
      await expect(
        sources.getByText("Original check: audit_second", { exact: true }),
      ).toBeVisible();
      const assertion = sources.getByRole("link", {
        name: /^Source assertion · revision 7/,
      });
      await expect(assertion).toBeVisible();
      await expect(assertion).toHaveAttribute(
        "href",
        /projects\/project_shared\/artifacts\/finding-materials\/source-assertion/,
      );
      await expect(assertion).toHaveAttribute("href", /revision=assertion-r7/);
      await expect(
        sources.getByRole("region", { name: "Your decision" }),
      ).toHaveCount(0);
      expect(reads).toHaveLength(2);
      const launch = sources.getByRole("button", {
        name: "Validate on target",
        exact: true,
      });
      await launch.focus();
      await page.keyboard.press("Enter");
      const dialog = page.getByRole("dialog");
      await expect(
        dialog.getByRole("button", { name: "Start validation", exact: true }),
      ).toBeEnabled();
      await expect(dialog).toContainText("https://target.test/");
      await expect(dialog).toContainText("12 model calls");
      expect(
        await dialog.evaluate(
          (element) => element.scrollWidth <= element.clientWidth,
        ),
      ).toBe(true);
      await page.keyboard.press("Escape");
      await expect(dialog).toHaveCount(0);
      await expect(launch).toBeFocused();

      // A check may finish while another page/tab is open. Keep the QueryClient
      // alive so the return exercises cached history rather than a cold reload.
      await page.getByRole("tab", { name: "Summary", exact: true }).click();
      records.push(metadata);
      const previousReads = historyReads;
      await page.getByRole("tab", { name: "History", exact: true }).click();
      await expect(sources.locator(".issues-check-record")).toHaveCount(1);
      expect(historyReads).toBe(previousReads + 1);
      await sources.getByText(/Saved record/).click();
      const retained = sources.getByRole("region", {
        name: "Direct verification",
      });
      await expect(retained.getByText("Inconclusive")).toBeVisible();
      await expect(
        retained.getByRole("link", { name: "Verification result" }),
      ).toHaveAttribute(
        "href",
        `/projects/${current.projectId}/artifacts/finding-materials/observation?revision=rev-1`,
      );
      await retained.scrollIntoViewIfNeeded();
      await page.screenshot({
        path: test.info().outputPath(`finding-history-${theme}-${width}.png`),
      });

      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBe(true);
      await expect(
        page
          .getByRole("region", { name: "Review", exact: true })
          .getByText("Not assessed", { exact: true })
          .first(),
      ).toBeVisible();
    });
  }
}
