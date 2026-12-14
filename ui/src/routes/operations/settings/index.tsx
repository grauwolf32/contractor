import "./settings.css";
import { useOperationsSnapshot } from "../context";
import { ModelSettings } from "./models";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useState } from "react";
import { Link } from "react-router";

import { usePublicAPI } from "../../../api/context";
import {
  getSchedulerSettings,
  replaceSchedulerSettings,
  schedulerLimitBounds,
  type SchedulerLimits,
  type SchedulerSettingsSnapshot,
} from "../../../api/operations";
import { queryKeys } from "../../../api/query-keys";
import { useSession } from "../../../auth/session";
import { writeConflict } from "../../../app/conflict";
import { ErrorNotice } from "../../../app/error-notice";
import { formatTimestamp } from "../../../app/format";
import { QueryView } from "../../../app/query-view";
import { Icon } from "../../../app/icon";
import {
  Button,
  Facts,
  Field,
  StatusGlyph,
  TechnicalDetails,
} from "../../../ui";
import { AppearanceSettings } from "../../settings/appearance";
import { GitKeySettings } from "../../settings/git-key";
import { SettingSection } from "../../settings/section";

function rows(settings?: SchedulerSettingsSnapshot) {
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

function Occupancy({
  data,
  failed,
}: {
  data: SchedulerSettingsSnapshot;
  failed: boolean;
}) {
  const { snapshot, stale } = useOperationsSnapshot();
  const sample = snapshot.schedulerCapacity;
  const saved = data.resource;
  if (failed || stale)
    return <p role="status">Usage unavailable. The last refresh failed.</p>;
  if (!sample) return <p>Current usage unavailable.</p>;
  if (sample.catalogDigest !== saved.catalogDigest)
    return <p>Usage unavailable. The model catalog changed.</p>;
  if (sample.revision !== saved.revision)
    return (
      <p role="status">Waiting for matching Scheduler settings and usage.</p>
    );
  if (
    Object.keys(sample.profiles).length !==
      Object.keys(saved.modelLimits).length ||
    Object.keys(saved.modelLimits).some(
      (id) => !Object.hasOwn(sample.profiles, id),
    )
  )
    return <p>Current usage unavailable.</p>;
  return (
    <section aria-label="Observed usage" className="ops-occupancy">
      <strong>Occupied places</strong> · {formatTimestamp(sample.observedAt)}
      {rows(data).map((row) => {
        const profile = sample.profiles[row.name];
        const used = row.pool === "tool" ? sample.toolLanes : profile!.occupied;
        const limit =
          row.pool === "tool"
            ? saved.maxConcurrentToolRuns
            : saved.modelLimits[row.name]!;
        return (
          <div key={row.name}>
            <b>{row.fact}</b> · {used} of {limit}
            {used > limit ? " · Draining" : null}
            {profile?.blockedRunId && (
              <div>
                Waiting for this model ·{" "}
                <Link to={"/runs/" + encodeURIComponent(profile.blockedRunId)}>
                  {profile.blockedRunId}
                </Link>
              </div>
            )}
          </div>
        );
      })}
    </section>
  );
}

function SchedulerSettings() {
  const api = usePublicAPI();
  const queryClient = useQueryClient();
  const query = useQuery({
    queryKey: queryKeys.operations.schedulerSettings,
    queryFn: () => getSchedulerSettings(api),
  });
  // Keep the entire original inventory visible until the user resets a stale draft.
  const [draft, setDraft] = useState<LimitDraft>();
  const [editBaseline, setEditBaseline] = useState<SchedulerSettingsSnapshot>();
  const [conflict, setConflict] = useState<string>();
  const [saved, setSaved] = useState<{
    revision: string;
    message: string;
  }>();

  const mutation = useMutation({
    mutationFn: ({ limits, etag }: { limits: SchedulerLimits; etag: string }) =>
      replaceSchedulerSettings(api, limits, etag),
    onSuccess: (current) => {
      queryClient.setQueryData(queryKeys.operations.schedulerSettings, current);
      void queryClient.invalidateQueries({
        queryKey: queryKeys.operations.snapshot,
      });
      setEditBaseline(undefined);
      setDraft(undefined);
      setConflict(undefined);
      setSaved({
        revision: current.resource.revision,
        message:
          current.resource.modelLimits["*"] !== undefined
            ? `Saved ${current.resource.modelLimits["*"]} using a model and ${current.resource.maxConcurrentToolRuns} without a model.`
            : "Model and tool limits saved.",
      });
    },
    onError: (error) => {
      setSaved(undefined);
      if (writeConflict(error) === "stale") {
        setConflict(
          "Another operator saved Scheduler settings first. The saved values are being reloaded; no overwrite occurred.",
        );
      }
      void query.refetch();
    },
  });

  const limits = rows(editBaseline ?? query.data);
  const displayedDraft =
    draft ??
    (query.data
      ? savedDraft(query.data)
      : ({ maxConcurrentToolRuns: "" } as LimitDraft));
  const validationErrors = Object.fromEntries(
    limits.map((limit) => [
      limit.name,
      validateLimit(limit, displayedDraft[limit.name] ?? ""),
    ]),
  ) as Record<string, string | undefined>;
  const invalid = limits.some(
    ({ name }) => validationErrors[name] !== undefined,
  );
  const stale =
    query.data !== undefined &&
    editBaseline !== undefined &&
    (query.data.resource.revision !== editBaseline.resource.revision ||
      query.data.etag !== editBaseline.etag);
  const dirty =
    draft !== undefined &&
    editBaseline !== undefined &&
    !sameDraft(draft, savedDraft(editBaseline));
  const conflictMessage =
    conflict ??
    (stale
      ? "Scheduler settings changed on the Server while this form was being edited. Reset to the saved values before making a new update."
      : undefined);

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setSaved(undefined);
    if (
      invalid ||
      editBaseline === undefined ||
      query.data === undefined ||
      stale
    ) {
      return;
    }
    mutation.mutate({
      limits: {
        modelLimits: Object.fromEntries(
          Object.keys(editBaseline.resource.modelLimits).map((id) => [
            id,
            Number(displayedDraft[id]),
          ]),
        ),
        maxConcurrentToolRuns: Number(displayedDraft.maxConcurrentToolRuns),
      },
      etag: editBaseline.etag,
    });
  };

  const changeLimit = (name: string, value: string) => {
    if (query.data === undefined) return;
    const next = { ...displayedDraft, [name]: value };
    if (sameDraft(next, savedDraft(query.data))) {
      setDraft(undefined);
      setEditBaseline(undefined);
      setConflict(undefined);
    } else {
      setEditBaseline((current) => current ?? query.data);
      setDraft(next);
    }
    setSaved(undefined);
    mutation.reset();
  };

  const reset = () => {
    if (query.data === undefined) {
      return;
    }
    mutation.reset();
    setEditBaseline(undefined);
    setDraft(undefined);
    setConflict(undefined);
    setSaved(undefined);
  };

  return (
    <SettingSection
      id="workflow-scheduling"
      eyebrow="Workflow Scheduler"
      title="Workflow scheduling"
      scope="Server-wide"
      about={
        <>
          <p>
            All projects share these limits. A step takes one place on each
            distinct model it uses and waits until all are available. Steps
            without a model have a separate limit. Actual throughput can be
            lower when compatible Runtime Agent slots are unavailable, and one
            Workflow Run may require several agents. When both need the same
            Runtime slot, model work has placement priority.
          </p>

          <p className="ui-caption">
            Pause your queue separately under{" "}
            <Link to="/runs?view=queue">Runs / Queue</Link>.
          </p>
        </>
      }
    >
      <QueryView
        query={query}
        loading={
          <p className="ops-loading" role="status">
            Loading saved scheduling settings…
          </p>
        }
      >
        {(data) => (
          <form className="ops-setting-form" onSubmit={submit}>
            <Occupancy data={data} failed={query.isRefetchError} />
            <TechnicalDetails summary="Saved scheduling settings">
              <Facts
                className="ops-glance"
                aria-label="Saved Scheduler settings"
                items={[
                  ...rows(data).map(({ name, fact }) => ({
                    term: fact,
                    value:
                      name === "maxConcurrentToolRuns"
                        ? data.resource.maxConcurrentToolRuns
                        : data.resource.modelLimits[name],
                  })),
                  {
                    term: "Last updated",
                    value: formatTimestamp(data.resource.updatedAt),
                  },
                ]}
                technical={[
                  ...rows(data).map(({ name, fact, pool }) => ({
                    term: fact,
                    value: (
                      <>
                        <code>{pool === "model" ? "modelLimits" : name}</code>,
                        the <code>{pool}</code> lane pool
                      </>
                    ),
                  })),
                  {
                    term: "Revision",
                    value: <code>{data.resource.revision}</code>,
                  },
                ]}
              />
            </TechnicalDetails>
            <div className="ops-scheduling-lanes">
              {limits.map((limit) => (
                <Field
                  key={limit.name}
                  className="ops-number-field"
                  label={limit.label}
                  hint={`${limit.hint} A whole number from ${limit.minimum} through ${limit.maximum}.`}
                  error={validationErrors[limit.name]}
                >
                  {(control) => (
                    <div className="ops-limit-control">
                      <Button
                        size="xs"
                        aria-label={`Decrease ${limit.label.toLowerCase()}`}
                        disabled={
                          mutation.isPending ||
                          Number(displayedDraft[limit.name]) <= limit.minimum
                        }
                        onClick={() =>
                          changeLimit(
                            limit.name,
                            String(
                              Math.max(
                                limit.minimum,
                                Number(
                                  displayedDraft[limit.name] || limit.minimum,
                                ) - 1,
                              ),
                            ),
                          )
                        }
                      >
                        −
                      </Button>
                      <input
                        {...control}
                        name={limit.name}
                        type="number"
                        inputMode="numeric"
                        min={limit.minimum}
                        max={limit.maximum}
                        step={1}
                        required
                        value={displayedDraft[limit.name]}
                        onChange={(event) =>
                          changeLimit(limit.name, event.target.value)
                        }
                      />
                      <Button
                        size="xs"
                        aria-label={`Increase ${limit.label.toLowerCase()}`}
                        disabled={
                          mutation.isPending ||
                          Number(displayedDraft[limit.name]) >= limit.maximum
                        }
                        onClick={() =>
                          changeLimit(
                            limit.name,
                            String(
                              Math.min(
                                limit.maximum,
                                Number(
                                  displayedDraft[limit.name] || limit.minimum,
                                ) + 1,
                              ),
                            ),
                          )
                        }
                      >
                        +
                      </Button>
                    </div>
                  )}
                </Field>
              ))}
            </div>
            <div className="ops-callout">
              <StatusGlyph tone="info" size={15} />
              <div>
                <strong>Changing limits</strong>
                <p>
                  Lowering a limit drains existing work naturally. It never
                  cancels active Runs or allocations. When both kinds of Run
                  wait for the same Runtime Agent, the Run using a model gets
                  it.
                </p>
              </div>
            </div>
            {conflictMessage === undefined ? null : (
              <div className="notice notice-warning" role="alert">
                {conflictMessage}
              </div>
            )}
            {mutation.error === null ||
            writeConflict(mutation.error) === "stale" ? null : (
              <ErrorNotice error={mutation.error} reconcileWrite />
            )}
            {saved === undefined ||
            saved.revision !== data.resource.revision ? null : (
              <div className="notice notice-success" role="status">
                {saved.message}
              </div>
            )}

            {dirty || stale || conflict !== undefined || mutation.isPending ? (
              <div className="ops-form-actions">
                <Button
                  variant="primary"
                  type="submit"
                  disabled={
                    invalid || !dirty || stale || conflict !== undefined
                  }
                  pending={mutation.isPending}
                  pendingLabel="Saving…"
                >
                  Save scheduling limits
                </Button>
                <Button
                  aria-label="Reset to saved values"
                  disabled={mutation.isPending || (!dirty && !stale)}
                  onClick={reset}
                >
                  Reset
                </Button>
              </div>
            ) : null}
            <div className="ops-setting-refresh">
              {" "}
              <Button
                variant="ghost"
                className="ops-push-end"
                disabled={mutation.isPending}
                pending={query.isFetching}
                pendingLabel="Reloading…"
                onClick={() => void query.refetch()}
              >
                Reload saved values
              </Button>
            </div>
          </form>
        )}
      </QueryView>
    </SettingSection>
  );
}

function SettingsDirectory({ scheduler }: { scheduler: boolean }) {
  return (
    <nav className="ops-settings-directory" aria-label="Settings on this page">
      {scheduler ? (
        <>
          {" "}
          <a href="#model-selection">
            <Icon name="library" size={14} /> Models
          </a>
          <a href="#workflow-scheduling">
            <Icon name="runs" size={14} /> Scheduling
          </a>
        </>
      ) : null}
      <a href="#repository-access">
        <Icon name="binding" size={14} /> Repository access
      </a>
      <a href="#appearance">
        <Icon name="settings" size={14} /> Appearance
      </a>
    </nav>
  );
}

function PersonalSettingsPage({ children }: { children: ReactNode }) {
  return (
    <section
      className="ops-page ops-settings-page"
      aria-labelledby="settings-heading"
    >
      <header className="ops-page-head">
        <div className="ops-page-heading">
          <h1 id="settings-heading" className="ops-page-title">
            Settings
          </h1>
          <p className="ops-page-lede">
            Manage the personal credential used by your private repository
            imports and choose the theme.
          </p>
        </div>
      </header>
      <div className="ops-page-body">{children}</div>
    </section>
  );
}

export function OperationsSettingsRoute() {
  const { session } = useSession();
  const canManageScheduler =
    session?.principal.capabilities.includes("operations") === true;
  // Under Operations the sections sit below the Settings heading (h2);
  // the personal page has only its h1 above them.
  const titleAs = canManageScheduler ? "h3" : "h2";
  const sections = (
    <div className="ops-settings">
      <SettingsDirectory scheduler={canManageScheduler} />
      <div className="ops-settings-columns">
        {canManageScheduler ? (
          <div className="ops-settings-execution">
            <div className="ops-settings-group">
              <span>
                <Icon name="operations" size={16} /> Execution
              </span>
              <small>Server-wide</small>
            </div>
            <ModelSettings />
            <SchedulerSettings />
          </div>
        ) : null}
        <div className="ops-settings-personal">
          <div className="ops-settings-group">
            <span>
              <Icon name="settings" size={16} /> Your workspace
            </span>
            <small>Personal</small>
          </div>
          <GitKeySettings titleAs={titleAs} />
          <AppearanceSettings titleAs={titleAs} />
        </div>
      </div>
    </div>
  );
  if (!canManageScheduler)
    return <PersonalSettingsPage>{sections}</PersonalSettingsPage>;
  return (
    <div className="ops-stack">
      <header className="ops-section-head">
        <div className="ops-section-heading">
          <h2 className="ops-section-title">Settings</h2>
          <p className="ops-section-description">
            Tune execution admission, manage the credentials used by repository
            imports and choose the theme.
          </p>
        </div>
      </header>
      {sections}
    </div>
  );
}
