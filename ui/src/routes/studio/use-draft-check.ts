import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { usePublicAPI } from "../../api/context";
import { validateWorkflowDraft } from "../../api/workflows";
import { useSession } from "../../auth/session";
import type { Draft } from "./document";

type Check =
  | { kind: "pending" }
  | { kind: "unconfirmed"; message: string }
  | {
      kind: "checked";
      verdict: Awaited<ReturnType<typeof validateWorkflowDraft>>;
    };

// A request belongs to exactly one edit. Returning to the same YAML through
// undo or revert must never resurrect the previous result.
export function useDraftCheck(
  draft: Draft,
  buffer: string,
  generation: number,
) {
  const api = usePublicAPI();
  const { session } = useSession();
  const allowed =
    draft.kind === "Workflow" &&
    session?.principal.capabilities.includes("operations");
  const current = useRef<AbortController | null>(null);
  const edit = useMemo(
    () => ({ draft, buffer, generation, allowed, api }),
    [draft, buffer, generation, allowed, api],
  );
  const [result, record] = useState<{ edit: typeof edit; check: Check }>();
  const check = result?.edit === edit ? result.check : undefined;
  const setCheck = (next: Check) => record({ edit, check: next });

  useLayoutEffect(() => {
    return () => {
      current.current?.abort();
      current.current = null;
    };
  }, [edit]);

  async function validate() {
    if (!allowed || buffer !== draft.source || current.current) return;
    const controller = new AbortController();
    current.current = controller;
    setCheck({ kind: "pending" });
    try {
      const verdict = await validateWorkflowDraft(
        api,
        draft.source,
        controller.signal,
      );
      if (!controller.signal.aborted) setCheck({ kind: "checked", verdict });
    } catch (error) {
      if (!controller.signal.aborted)
        setCheck({
          kind: "unconfirmed",
          message:
            error instanceof RangeError
              ? error.message
              : "Server check unconfirmed. Your draft is still here. Select Validate to try again.",
        });
    } finally {
      if (current.current === controller) current.current = null;
    }
  }
  function invalidate() {
    current.current?.abort();
    current.current = null;
    record(undefined);
  }
  return { allowed, check, validate, invalidate };
}
