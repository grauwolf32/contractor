import { pollInterval } from "./polling";

export const DASHBOARD_REFRESH_MS = 20_000;

const refresh = pollInterval({
  interval: DASHBOARD_REFRESH_MS,
  maxInterval: 15 * 60_000,
});

// Signed continuations pin a cutoff. Only the visible first page follows
// new results. TanStack Query pauses its interval in background tabs.
export function dashboardPolling(cursor: string | undefined, paused = false) {
  return {
    refetchInterval: cursor || paused ? false : refresh,
    refetchIntervalInBackground: false,
  } as const;
}
