import { describe, expect, it, vi } from "vitest";

import { deferred } from "../test/deferred";
import { loadAllPages, loadCompletePages } from "./pages";

// LIM-UI-15 in docs/spec/platform/limits.md.
const MAXIMUM_LOADED_PAGES = 20;

/** A Server list of `pages` pages of 50 items, with a cursor per page. */
function pagedList(pages: number) {
  return vi.fn(async (cursor: string | undefined) => {
    const index = cursor === undefined ? 0 : Number(cursor);
    return {
      items: Array.from({ length: 50 }, (_, item) => `${index}:${item}`),
      page:
        index + 1 < pages
          ? { hasMore: true, nextCursor: String(index + 1) }
          : { hasMore: false },
    };
  });
}

describe("loadAllPages", () => {
  it("reads every page of a list within the cap", async () => {
    const load = pagedList(3);
    await expect(loadAllPages(load)).resolves.toMatchObject({
      truncated: false,
      error: null,
    });
    expect(load).toHaveBeenCalledTimes(3);
  });

  it("stops at the cap for an owner with more pages and reports truncation", async () => {
    const load = pagedList(MAXIMUM_LOADED_PAGES * 3);
    const loaded = await loadAllPages(load);
    expect(load).toHaveBeenCalledTimes(MAXIMUM_LOADED_PAGES);
    expect(loaded.items).toHaveLength(MAXIMUM_LOADED_PAGES * 50);
    expect(loaded).toMatchObject({ truncated: true, error: null });
  });

  it("is not truncated when the last allowed page is the last page", async () => {
    const loaded = await loadAllPages(pagedList(MAXIMUM_LOADED_PAGES));
    expect(loaded).toMatchObject({ truncated: false, error: null });
  });

  it("throws a failed first page and keeps pages read before a failed continuation", async () => {
    await expect(
      loadAllPages(async () => {
        throw new Error("down");
      }),
    ).rejects.toThrow("down");
    const load = pagedList(5);
    load.mockImplementationOnce(async () => ({
      items: ["0:0"],
      page: { hasMore: true, nextCursor: "1" },
    }));
    load.mockRejectedValueOnce(new Error("lost"));
    await expect(loadAllPages(load)).resolves.toMatchObject({
      items: ["0:0"],
      truncated: false,
      error: new Error("lost"),
    });
  });

  it.each([
    ["a missing cursor", { hasMore: true }],
    ["a repeated cursor", { hasMore: true, nextCursor: "again" }],
  ])("ends at %s", async (_, page) => {
    const load = vi.fn(async () => ({ items: [1], page }));
    const loaded = await loadAllPages(load);
    expect(loaded.error?.message).toBe(
      "Server returned an invalid page continuation",
    );
    expect(load.mock.calls.length).toBeLessThanOrEqual(2);
  });

  it("stops between pages when aborted", async () => {
    const controller = new AbortController();
    const load = pagedList(5);
    load.mockImplementationOnce(async () => {
      controller.abort();
      return { items: ["0:0"], page: { hasMore: true, nextCursor: "1" } };
    });
    await expect(
      loadAllPages(load, { signal: controller.signal }),
    ).rejects.toThrow();
    expect(load).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["complete", { hasMore: false }],
    ["truncated", { hasMore: true, nextCursor: "next" }],
    ["invalid continuation", { hasMore: true }],
  ])("rejects an abort while a %s page resolves", async (_, page) => {
    const controller = new AbortController();
    const reason = new Error("list is no longer needed");
    const pending = deferred<{ items: number[]; page: typeof page }>();
    const load = vi.fn(() => pending.promise);
    const result = loadAllPages(load, {
      signal: controller.signal,
      maximumPages: 1,
    });
    const rejected = expect(result).rejects.toBe(reason);
    controller.abort(reason);
    pending.resolve({ items: [1], page });
    await rejected;
    expect(load).toHaveBeenCalledTimes(1);
  });

  it.each([0, 1])(
    "preserves the abort reason after %i successful pages when transport rejects",
    async (successfulPages) => {
      const controller = new AbortController();
      const reason = new Error("list is no longer needed");
      const started = deferred<void>();
      const pending = deferred<never>();
      const load = vi.fn(async () => {
        if (load.mock.calls.length <= successfulPages) {
          return { items: [1], page: { hasMore: true, nextCursor: "next" } };
        }
        started.resolve();
        return pending.promise;
      });
      const result = loadAllPages(load, { signal: controller.signal });
      const rejected = expect(result).rejects.toBe(reason);
      await started.promise;
      controller.abort(reason);
      pending.reject(new Error("transport closed"));
      await rejected;
      expect(load).toHaveBeenCalledTimes(successfulPages + 1);
    },
  );
});

describe("loadCompletePages", () => {
  it("rejects a cancelled final page instead of returning a complete list", async () => {
    const controller = new AbortController();
    const reason = new Error("picker closed");
    const load = vi.fn(async () => {
      controller.abort(reason);
      return { items: [1], page: { hasMore: false } };
    });
    await expect(
      loadCompletePages("Choices", load, { signal: controller.signal }),
    ).rejects.toBe(reason);
    expect(load).toHaveBeenCalledTimes(1);
  });

  it("returns a complete list and refuses a truncated or broken one", async () => {
    await expect(
      loadCompletePages("Workflow inventory", pagedList(2)),
    ).resolves.toHaveLength(100);
    await expect(
      loadCompletePages(
        "Workflow inventory",
        pagedList(MAXIMUM_LOADED_PAGES + 1),
      ),
    ).rejects.toThrow(
      "Workflow inventory has more entries than can be read at once, so it is incomplete.",
    );
    const load = pagedList(3);
    load.mockImplementationOnce(async () => ({
      items: ["0:0"],
      page: { hasMore: true },
    }));
    await expect(loadCompletePages("Workflow inventory", load)).rejects.toThrow(
      "Server returned an invalid page continuation",
    );
  });
});
