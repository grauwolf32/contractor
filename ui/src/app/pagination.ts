import { useState } from "react";
import { type NavigateOptions, useSearchParams } from "react-router";
import { nextPageCursor, type PageContinuation } from "../api/pages";

/** CursorControls props for one position in a cursor stack. */
export interface CursorStackControls {
  canGoBack: boolean;
  nextCursor?: string;
  onBack: () => void;
  onNext: (cursor: string) => void;
}

function stackControls(
  cursors: readonly string[],
  change: (next: readonly string[]) => void,
  page: PageContinuation | undefined,
): CursorStackControls {
  const next = nextPageCursor(page);
  return {
    canGoBack: cursors.length > 0,
    ...(next === undefined ? {} : { nextCursor: next }),
    onBack: () => change(cursors.slice(0, -1)),
    onNext: (cursor) => change([...cursors, cursor]),
  };
}

/**
 * Cursors of the pages visited after the first one, kept in component state.
 * The stack is empty on the first page.
 */
export function useCursorStack(initial: readonly string[] = []) {
  const [cursors, setCursors] = useState<readonly string[]>(initial);
  return {
    cursors,
    cursor: cursors.at(-1),
    reset: () => setCursors([]),
    controls: (page: PageContinuation | undefined) =>
      stackControls(cursors, setCursors, page),
  };
}

/**
 * Cursors of the pages visited after the first one, kept as repeated search
 * parameters next to the filters they were issued for, so any navigation
 * that changes the filters drops them together.
 */
export function useURLCursorStack({
  param = "cursor",
  navigateOptions = { preventScrollReset: true },
  onChange,
  clearOnChange = [],
}: {
  param?: string;
  navigateOptions?: NavigateOptions;
  onChange?: () => void;
  /** Selection tied to this page, removed atomically with a cursor change. */
  clearOnChange?: readonly string[];
} = {}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const cursors = searchParams.getAll(param);
  function change(nextCursors: readonly string[]): void {
    const next = new URLSearchParams(searchParams);
    next.delete(param);
    for (const name of clearOnChange) next.delete(name);
    for (const value of nextCursors) next.append(param, value);
    setSearchParams(next, navigateOptions);
    onChange?.();
  }
  return {
    cursor: cursors.at(-1),
    reset: () => change([]),
    controls: (page: PageContinuation | undefined) =>
      stackControls(cursors, change, page),
  };
}
