import { useLayoutEffect, useRef } from "react";

/** New scopes and reports start at their heading without moving the report list. */
export function useReportStart() {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const pane = ref.current?.closest<HTMLElement>(".ui-panes-detail");
    if (pane) pane.scrollTop = 0;
    if (window.innerWidth <= 820 && document.scrollingElement)
      document.scrollingElement.scrollTop = 0;
  }, []);
  return ref;
}
