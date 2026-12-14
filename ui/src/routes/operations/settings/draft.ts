import { useState } from "react";
import {
  useMutation,
  useQueryClient,
  type UseQueryResult,
} from "@tanstack/react-query";
import { writeConflict } from "../../../app/conflict";

// Each settings resource owns its ETag. Keep the original inventory together
// with its draft even if an Operations invalidation replaces the saved values.
export function useSettingsDraft<S extends { etag: string | undefined }, V>(
  query: UseQueryResult<S>,
  key: readonly unknown[],
  read: (snapshot: S) => V | undefined,
  equal: (a: V, b: V) => boolean,
  replace: (value: V, etag: string) => Promise<S>,
  afterSave?: () => void,
) {
  const client = useQueryClient();
  const [edit, setEdit] = useState<{ base: S; value: V }>();
  const [conflict, setConflict] = useState(false);
  const mutation = useMutation({
    mutationFn: ({ value, etag }: { value: V; etag: string }) =>
      replace(value, etag),
    retry: false,
    onSuccess: async (saved) => {
      await client.cancelQueries({ queryKey: key, exact: true });
      client.setQueryData(key, saved);
      setEdit(undefined);
      setConflict(false);
      afterSave?.();
    },
    onError: async (error) => {
      if (writeConflict(error) === "stale") setConflict(true);
      await query.refetch();
    },
  });
  const base = edit?.base ?? query.data;
  const original = base && read(base);
  const value = edit?.value ?? original;
  const stale = conflict || (!!edit && edit.base.etag !== query.data?.etag);
  const locked = stale || mutation.isPending;
  function discard() {
    if (mutation.isPending) return;
    setEdit(undefined);
    setConflict(false);
    mutation.reset();
  }
  function change(next: V) {
    if (!base || !original || locked) return;
    setEdit(equal(original, next) ? undefined : { base, value: next });
    mutation.reset();
  }
  const canSave = !!edit && !locked && !query.isRefetchError;
  function save(onError: () => void) {
    if (canSave && edit?.base.etag)
      mutation.mutate({ value: edit.value, etag: edit.base.etag }, { onError });
  }
  return {
    query,
    base,
    original,
    value,
    change,
    discard,
    save,
    stale,
    locked,
    canSave,
    dirty: !!edit,
    pending: mutation.isPending,
    error: mutation.error,
    saved: mutation.isSuccess && mutation.data.etag === query.data?.etag,
  };
}
