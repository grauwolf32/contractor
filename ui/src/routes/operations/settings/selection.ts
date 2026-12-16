import { useQuery } from "@tanstack/react-query";
import { usePublicAPI } from "../../../api/context";
import {
  getModelSelection,
  replaceModelSelection,
  sameModelSelection,
  compatibleModelSelection,
  MODEL_ROLES,
  modelPolicyRole,
  followsWorker,
  type ModelSelectionValue,
} from "../../../api/model-selection";
import { queryKeys } from "../../../api/query-keys";
import { useSettingsDraft } from "./draft";

export const labels = {
  planner: "Planner",
  worker: "Worker",
  assistant: "Assistant",
  summarizer: "Summarizer",
  audit_completion_worker: "Audit completion",
};
type Role = (typeof MODEL_ROLES)[number];
export function inheritedChoice(role: Role) {
  return followsWorker(role) ? "Use Worker model" : "Use default";
}

export function useModels() {
  const api = usePublicAPI();
  const query = useQuery({
    queryKey: queryKeys.operations.modelSelection,
    queryFn: () => getModelSelection(api),
  });
  const state = useSettingsDraft(
    query,
    queryKeys.operations.modelSelection,
    (s) => s.resource.selection,
    sameModelSelection,
    (value, etag) => replaceModelSelection(api, value, etag),
  );
  const options = state.base?.resource.models ?? [];
  const { original, value } = state;
  const overrides = MODEL_ROLES.filter(
    (role) => value?.roles[role] !== undefined,
  );
  const changes =
    value && original
      ? [
          ...(original.defaultModel !== value.defaultModel
            ? [
                {
                  label: "Default",
                  before: original.defaultModel,
                  after: value.defaultModel,
                },
              ]
            : []),
          ...MODEL_ROLES.filter(
            (r) => value.roles[r] !== original.roles[r],
          ).map((r) => ({
            label: labels[r],
            before: original.roles[r] ?? inheritedChoice(r),
            after: value.roles[r] ?? inheritedChoice(r),
          })),
        ]
      : [];
  const compatible = (v: ModelSelectionValue) =>
    compatibleModelSelection(v, options);
  return {
    ...state,
    options,
    changes,
    compatible,
    overrides,
    supported: (model: ModelOption) =>
      MODEL_ROLES.filter((r) => model.policies[modelPolicyRole(r)]).map(
        (r) => labels[r],
      ),
    roleLabels: (id?: string) =>
      overrides
        .filter((r) => !id || value?.roles[r] === id)
        .map((r) => labels[r]),
    canSave: state.canSave && !!value && compatible(value),
  };
}
export type Models = ReturnType<typeof useModels>;
export type ModelOption = Awaited<
  ReturnType<typeof getModelSelection>
>["resource"]["models"][number];
