import { useOperationsSnapshot } from "../context";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useSettingsDraft } from "./draft";
import { usePublicAPI } from "../../../api/context";
import {
  getSchedulerSettings,
  replaceSchedulerSettings,
  schedulerLimitBounds,
  type SchedulerSettingsSnapshot,
} from "../../../api/operations";
import { queryKeys } from "../../../api/query-keys";

export function rows(settings?: SchedulerSettingsSnapshot) {
  return [
    ...Object.keys(settings?.resource.modelLimits ?? {})
      .sort()
      .map((id) => ({
        name: id,
        pool: "model",
        label:
          id === "*"
            ? "Concurrent Runs using a model"
            : `Concurrent steps · ${id}`,
        fact: id === "*" ? "Using a model" : id,
        hint:
          id === "*"
            ? "Runs whose current step calls a model."
            : "One place for each active step using this model, shared by all projects.",
        ...schedulerLimitBounds("modelLimits"),
      })),
    {
      name: "maxConcurrentToolRuns",
      pool: "tool",
      label: "Concurrent Runs without a model",
      fact: "Without a model",
      hint: "Runs whose current step calls no model, such as a scanner.",
      ...schedulerLimitBounds("maxConcurrentToolRuns"),
    },
  ];
}
type LimitDraft = Record<string, string>;
function savedDraft(settings: SchedulerSettingsSnapshot): LimitDraft {
  return {
    ...Object.fromEntries(
      Object.entries(settings.resource.modelLimits).map(([id, n]) => [
        id,
        String(n),
      ]),
    ),
    maxConcurrentToolRuns: String(settings.resource.maxConcurrentToolRuns),
  };
}

function sameDraft(left: LimitDraft, right: LimitDraft) {
  return (
    Object.keys(left).length === Object.keys(right).length &&
    Object.keys(left).every((k) => left[k] === right[k])
  );
}

function validateLimit(
  { label, minimum, maximum }: ReturnType<typeof rows>[number],
  value: string,
): string | undefined {
  if (value.trim() === "") {
    return `Enter a maximum from ${minimum} through ${maximum}.`;
  }
  if (!/^[0-9]+$/.test(value)) {
    return `${label} must be a whole number.`;
  }
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < minimum || parsed > maximum) {
    return `${label} must be from ${minimum} through ${maximum}.`;
  }
  return undefined;
}

function useOccupancy(
  settings: SchedulerSettingsSnapshot | undefined,
  failed: boolean,
) {
  const { snapshot, stale } = useOperationsSnapshot();
  const sample = snapshot.schedulerCapacity;
  const saved = settings?.resource;
  if (!saved) return {};
  if (failed || stale)
    return { notice: "Usage unavailable. The last refresh failed." };
  if (!sample) return { notice: "Current usage unavailable." };
  if (sample.catalogDigest !== saved.catalogDigest)
    return { notice: "Usage unavailable. The model catalog changed." };
  if (sample.revision !== saved.revision)
    return { notice: "Waiting for matching Scheduler settings and usage." };
  if (
    Object.keys(sample.profiles).length !==
      Object.keys(saved.modelLimits).length ||
    Object.keys(saved.modelLimits).some(
      (id) => !Object.hasOwn(sample.profiles, id),
    )
  )
    return { notice: "Current usage unavailable." };
  return { sample };
}
export function useScheduling() {
  const api = usePublicAPI();
  const client = useQueryClient();
  const refreshUsage = () => {
    void client.invalidateQueries({
      queryKey: queryKeys.operations.snapshot,
      exact: true,
    });
  };
  const query = useQuery({
    queryKey: queryKeys.operations.schedulerSettings,
    queryFn: () => getSchedulerSettings(api),
  });
  const state = useSettingsDraft(
    query,
    queryKeys.operations.schedulerSettings,
    savedDraft,
    sameDraft,
    (value, etag) => {
      const { maxConcurrentToolRuns, ...models } = value;
      return replaceSchedulerSettings(
        api,
        {
          modelLimits: Object.fromEntries(
            Object.entries(models).map(([id, v]) => [id, Number(v)]),
          ),
          maxConcurrentToolRuns: Number(maxConcurrentToolRuns),
        },
        etag,
      );
    },
    refreshUsage,
  );
  const { sample, notice } = useOccupancy(
    state.base,
    query.isRefetchError || state.stale,
  );
  const limits = state.base
    ? rows(state.base).map((row) => {
        const value = state.value![row.name]!;
        const saved = Number(state.original![row.name]);
        const usage =
          row.pool === "tool"
            ? { occupied: sample?.toolLanes }
            : sample?.profiles[row.name];
        const used = usage?.occupied;
        const error = validateLimit(row, value);
        const changed = value !== state.original![row.name];
        return {
          ...row,
          saved,
          value,
          changed,
          error,
          used,
          blocked:
            usage && "blockedRunId" in usage ? usage.blockedRunId : undefined,
          full: used !== undefined && used >= saved,
          drain:
            changed &&
            !error &&
            used !== undefined &&
            used > Number(value) &&
            Number(value) < saved,
        };
      })
    : [];
  function update(ids: string[], value: string) {
    if (!state.value) return;
    const next = { ...state.value };
    const normalized = value.replace(/^0+(?=[0-9])/, "");
    for (const id of ids) if (Object.hasOwn(next, id)) next[id] = normalized;
    state.change(next);
  }
  const invalid = limits.some((row) => row.error);
  return {
    ...state,
    limits,
    sample,
    notice,
    refreshUsage,
    update,
    canSave: state.canSave && !invalid,
    save: (onError: () => void) => {
      if (!invalid) state.save(onError);
    },
  };
}
export type Scheduling = ReturnType<typeof useScheduling>;
export type LimitRow = Scheduling["limits"][number];
