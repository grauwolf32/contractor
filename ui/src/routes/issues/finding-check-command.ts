import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { getProjectFinding, type ProjectFinding } from "../../api/audits";
import { usePublicAPI } from "../../api/context";
import { PublicAPIError } from "../../api/error";
import type { ExactArtifactRef } from "../../api/artifacts";
import { getProject } from "../../api/projects";
import { getConfiguration } from "../../api/operations";
import { queryKeys } from "../../api/query-keys";
import { cancelRun, isTerminalRunState } from "../../api/runs";
import {
  createProjectRun,
  getWorkflow,
  type CreateProjectRunRequest,
} from "../../api/workflows";
import { RunDraftKeyring } from "../../run-drafts/idempotency";
import { runStatusQuery } from "../runs/status";
import { checkHistoryKey } from "./finding-check-data";

export interface FindingCheckSelection {
  method?: "http" | "source";
  source?: ExactArtifactRef;
  baselineSource?: ExactArtifactRef;
  receiptId: string;
  title: string;
  assertion: string;
  baseline?: ExactArtifactRef;
  conditions?: string[];
  materials: ExactArtifactRef[];
}

/** The Finding page owns the command across History tabs and dialog closing. */
export function useFindingCheckLaunch(
  projectId: string,
  findingId: string,
  finding: ProjectFinding | undefined,
) {
  const api = usePublicAPI(),
    cache = useQueryClient();
  const [selection, setSelection] = useState<
    FindingCheckSelection & { revision: number }
  >();
  const [open, setOpen] = useState(false);
  const [observed, setObserved] = useState<{
    runId: string;
    receiptId: string;
  }>();
  const keyring = useRef(new RunDraftKeyring());
  const sourceMethod = selection?.method === "source";
  const workflowName = `finding-${sourceMethod ? "source" : "http"}-${selection?.baseline ? "retest" : "validation"}`;
  const project = useQuery({
    queryKey: queryKeys.projects.detail(projectId),
    queryFn: ({ signal }) => getProject(api, projectId, signal),
    enabled: open,
    retry: false,
  });
  const workflow = useQuery({
    queryKey: queryKeys.workflows.detail(workflowName, "1"),
    queryFn: ({ signal }) => getWorkflow(api, workflowName, "1", signal),
    enabled: open,
    retry: false,
  });
  const stage = workflow.data?.stages[workflow.data.entryStage];
  const worker = stage?.executionConfig.agents.validator;
  const ref = worker?.modelPolicy;
  const policy = useQuery({
    queryKey: queryKeys.configurations.detail(
      "model-policies",
      ref?.policyId ?? "",
      ref?.version ?? "",
    ),
    queryFn: async ({ signal }) => {
      if (!ref) throw new Error("The selected check has no model policy");
      const value = await getConfiguration(
        api,
        "model-policies",
        ref.policyId,
        ref.version,
        signal,
      );
      if (value.ref.digest !== ref.digest)
        throw new Error(
          "The published model policy changed; refresh the selection",
        );
      return value;
    },
    enabled: open && !!ref,
    retry: false,
  });
  const context = {
    target: sourceMethod ? undefined : project.data?.httpTarget?.url,
    credential: sourceMethod ? undefined : project.data?.httpTarget?.credential,
    budget: policy.data?.body,
    executor: stage?.agents.validator?.template,
    worker,
    profile: workflow.data?.ref,
  };
  const armed = useRef<
    | { request: CreateProjectRunRequest; key: string; context: typeof context }
    | undefined
  >(undefined);
  const [submitted, setSubmitted] = useState<typeof context>();
  const launch = useMutation({
    mutationFn: (value: NonNullable<typeof armed.current>) =>
      createProjectRun(api, projectId, value.request, value.key),
    onSuccess: (value, command) => {
      const receiptId = command.request.findingCheck!.receiptId;
      setObserved({ runId: value.runId, receiptId });
      setOpen(false);
      void cache.resetQueries({
        queryKey: checkHistoryKey(projectId, receiptId),
        exact: true,
      });
    },
    retry: false,
  });
  const runId = observed?.runId;
  const run = useQuery({
    ...runStatusQuery(api, runId ?? "", true),
    enabled: !!runId,
    retry: false,
  });
  const refreshed = useRef("");
  useEffect(() => {
    if (
      !observed ||
      !run.data ||
      !isTerminalRunState(run.data.state) ||
      refreshed.current === observed.runId
    )
      return;
    refreshed.current = observed.runId;
    void cache.invalidateQueries({
      queryKey: ["project-findings", projectId, findingId],
      exact: true,
    });
    void cache.resetQueries({
      queryKey: checkHistoryKey(projectId, observed.receiptId),
      exact: true,
    });
  }, [cache, projectId, findingId, observed, run.data]);
  const cancellation = useMutation({
    mutationFn: (id: string) =>
      cancelRun(api, id, "Stop the Finding check at the researcher's request"),
    onSuccess: (_, id) =>
      cache.invalidateQueries({
        queryKey: queryKeys.runs.detail(id),
        exact: true,
      }),
    retry: false,
  });
  const permanent =
    launch.error instanceof PublicAPIError &&
    launch.error.status >= 400 &&
    launch.error.status < 500 &&
    ![408, 429].includes(launch.error.status);
  function clearCommand() {
    armed.current = undefined;
    keyring.current = new RunDraftKeyring();
    launch.reset();
    setSubmitted(undefined);
  }
  function configure(value: FindingCheckSelection) {
    if (!finding) return;
    // An unconfirmed request must be resolved before deliberately starting another.
    if (armed.current && !launch.isSuccess && !permanent) {
      setOpen(true);
      return;
    }
    clearCommand();
    setSelection({ ...value, revision: finding.revision });
    setOpen(true);
  }
  const refresh = useMutation({
    mutationFn: async () => {
      const value = await cache.fetchQuery({
        queryKey: ["project-findings", projectId, findingId],
        queryFn: ({ signal }) =>
          getProjectFinding(api, projectId, findingId, signal),
        staleTime: 0,
      });
      await Promise.all([
        project.refetch({ throwOnError: true }),
        workflow.refetch({ throwOnError: true }),
        ...(ref ? [policy.refetch({ throwOnError: true })] : []),
      ]);
      return value;
    },
    onSuccess: (value) => {
      clearCommand();
      setSelection((old) => (old ? { ...old, revision: value.revision } : old));
    },
    retry: false,
  });
  function submit() {
    if (!selection || !finding) return;
    if (!armed.current) {
      if (
        (sourceMethod ? !selection.source : !context.target) ||
        !context.budget ||
        !context.executor
      )
        return;
      const request: CreateProjectRunRequest = {
        workflow: `${workflowName}@1`,
        findingCheck: {
          findingId,
          receiptId: selection.receiptId,
          revision: selection.revision,
          assertion: selection.assertion,
          ...(selection.baseline ? { baseline: selection.baseline } : {}),
          ...(sourceMethod && selection.source
            ? { source: selection.source }
            : {}),
        },
      };
      armed.current = {
        request,
        key: keyring.current.keyFor(request, `project:${projectId}`),
        context,
      };
      setSubmitted(context);
    }
    launch.mutate(armed.current);
  }
  return {
    selection,
    sourceMethod,
    setSource: (source: ExactArtifactRef) =>
      setSelection((old) => (old ? { ...old, source } : old)),
    configure,
    open,
    close: () => setOpen(false),
    frozen: !!submitted,
    project,
    workflow,
    policy,
    context: submitted ?? context,
    launch,
    run,
    runId,
    cancellation,
    permanent,
    refresh,
    submit,
    stale: !!selection && !!finding && selection.revision !== finding.revision,
    setAssertion: (assertion: string) =>
      setSelection((old) => (old ? { ...old, assertion } : old)),
  };
}
export type FindingCheckLaunch = ReturnType<typeof useFindingCheckLaunch>;
