import { useLayoutEffect } from "react";

/**
 * Moves focus to `target` once when `focus` turns on, then reports the
 * request used up, so a later visit to the same item leaves focus alone.
 *
 * A layout effect, so focus moves in the commit that shows the target. The
 * move after a decision is a navigation, which React commits in a
 * transition and runs passive effects for in a later task: until then
 * focus sat on <body>, as the decision bar that had it was gone.
 */
export function useFocusRequest(
  target: { readonly current: HTMLElement | null },
  focus: boolean,
  onFocused: () => void,
) {
  useLayoutEffect(() => {
    if (!focus) return;
    target.current?.focus();
    onFocused();
  }, [focus, onFocused, target]);
}
