import "./parallelism.css";
import { useId, useState } from "react";
import { Link, useBeforeUnload, useBlocker } from "react-router";

import { Dialog, DialogHeader } from "../../../app/dialog";
import { ErrorNotice } from "../../../app/error-notice";
import { QueryView } from "../../../app/query-view";
import { formatNumber, formatTimestamp } from "../../../app/format";
import { Icon } from "../../../app/icon";
import {
  AlertDialog,
  Button,
  Facts,
  IconButton,
  TechnicalDetails,
} from "../../../ui";
import { Assignment } from "./models";
import { labels, useModels, type Models } from "./selection";
import { rows, useScheduling, type Scheduling } from "./scheduling";
import { ModelCatalog } from "./catalog";

type Editors = { models: Models; schedule: Scheduling };

function LimitsHelp({ close }: { close: () => void }) {
  const heading = useId();
  return (
    <Dialog
      className="ui-dialog ui-panel mp-dialog"
      labelledBy={heading}
      onRequestClose={close}
      dismissOnBackdrop
    >
      <DialogHeader
        id={heading}
        title="How limits work"
        close={{ label: "Close help", onClose: close }}
      />
      <div>
        <h3>One place per model</h3>
        <p>
          Each step takes one place on every distinct model it uses. It waits
          until all are available. Projects share the limits. Steps without a
          model use the separate tool limit.
        </p>
      </div>
      <div>
        <h3>Changing limits</h3>
        <p>
          Lowering a limit lets active work finish. New work waits until usage
          drops below the new limit. Bars show occupied places against the saved
          limits. A waiting run is the last one observed.
        </p>
      </div>
      <div>
        <h3>Runtime capacity</h3>
        <p>
          A higher limit cannot create Runtime slots. One Workflow Run may
          require several agents. Model work takes priority when competing for
          the same slot. Pause your queue separately in{" "}
          <Link to="/runs?view=queue">Runs / Queue</Link>.
        </p>
      </div>
      <div>
        <h3>Model choices</h3>
        <p>
          Choose the default in the first column. Existing runs, check drafts
          and prepared evaluations keep their choices. Project, run and
          evaluation overrides take precedence. Compactors follow their Worker
          or Planner.
        </p>
      </div>
    </Dialog>
  );
}

function SavedSettings({ schedule, models }: Editors) {
  const resource = schedule.query.data?.resource;
  const saved = models.query.data?.resource;
  const current = saved?.models.find(
    (m) => m.id === saved.selection?.defaultModel,
  );
  return (
    <div className="mp-meta">
      <div>
        <span>
          <Icon name="clock" size={14} />
          {schedule.notice ??
            (schedule.sample
              ? "Usage · " + formatTimestamp(schedule.sample.observedAt)
              : "Usage unavailable")}
        </span>
        <IconButton
          label="Reload saved values"
          variant="ghost"
          size="xs"
          icon={<Icon name="refresh" size={15} />}
          pending={schedule.query.isFetching || models.query.isFetching}
          disabled={schedule.pending || models.pending}
          onClick={() => {
            schedule.refreshUsage();
            void schedule.query.refetch();
            void models.query.refetch();
          }}
        />
      </div>
      {saved?.selection && (
        <TechnicalDetails summary="Saved selection and limits">
          <Facts
            size="sm"
            aria-label="Saved model selection"
            items={[
              { term: "Saved default", value: saved.selection.defaultModel },
              {
                term: "Context window",
                value: current
                  ? formatNumber(current.contextWindowTokens) + " tokens"
                  : "Unavailable",
              },
              ...Object.entries(saved.selection.roles).map(([role, value]) => ({
                term: labels[role as keyof typeof labels],
                value,
              })),
              { term: "Revision", value: saved.revision },
              { term: "Catalog", wide: true, value: saved.catalogDigest },
            ]}
          />
        </TechnicalDetails>
      )}
      {resource && (
        <TechnicalDetails
          summary="Saved scheduling settings"
          defaultOpen={schedule.stale}
        >
          <Facts
            size="sm"
            aria-label="Saved Scheduler settings"
            items={[
              ...rows(schedule.query.data).map(({ name, fact }) => ({
                term: fact,
                value:
                  name === "maxConcurrentToolRuns"
                    ? resource.maxConcurrentToolRuns
                    : resource.modelLimits[name],
              })),
              {
                term: "Last updated",
                value: formatTimestamp(resource.updatedAt),
              },
            ]}
            technical={[
              {
                term: "Using a model",
                value: (
                  <>
                    <code>modelLimits</code>, the model lane pool
                  </>
                ),
              },
              {
                term: "Without a model",
                value: (
                  <>
                    <code>maxConcurrentToolRuns</code>, the tool lane pool
                  </>
                ),
              },
              { term: "Revision", value: <code>{resource.revision}</code> },
              { term: "Catalog", wide: true, value: resource.catalogDigest },
              { term: "Usage revision", value: schedule.sample?.revision },
              {
                term: "Observed catalog",
                wide: true,
                value: schedule.sample?.catalogDigest,
              },
            ]}
          />
        </TechnicalDetails>
      )}
    </div>
  );
}

function Changes({ models, schedule }: Editors) {
  const [review, setReview] = useState(false);
  const heading = useId();
  const pending = models.pending || schedule.pending;
  const limits = schedule.limits.filter((l) => l.changed);
  const drain = limits.some((l) => l.drain);
  const mixed = models.dirty && schedule.dirty;
  const stale = models.stale || schedule.stale;
  if (stale && review) setReview(false);
  const needsReview =
    !stale && (review || limits.length > 1 || drain || models.dirty);
  const details = [
    ...models.changes.map((c) => c.label + " " + c.before + " → " + c.after),
    ...limits.map((l) => l.fact + " " + l.saved + " → " + (l.value || "—")),
  ];
  const count = details.length;
  const invalid = limits.find((l) => l.error);
  const closeReview = () => setReview(false);
  const schedulerButton = (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        schedule.save(closeReview);
      }}
    >
      <Button
        type="submit"
        variant="primary"
        disabled={!schedule.canSave || pending}
        pending={schedule.pending}
        pendingLabel="Saving…"
      >
        Save scheduling limits
      </Button>
    </form>
  );
  const modelButton = (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        models.save(closeReview);
      }}
    >
      <Button
        type="submit"
        variant="primary"
        disabled={!models.canSave || pending}
        pending={models.pending}
        pendingLabel="Saving…"
      >
        Save model defaults
      </Button>
    </form>
  );
  return (
    <>
      <div className="mp-tray">
        <div role="status">
          <strong>
            {invalid
              ? "Check your limits"
              : drain
                ? "Lowering limits keeps active work running"
                : count === 1
                  ? "Unsaved change"
                  : count + " unsaved changes"}
          </strong>
          <p>
            {invalid
              ? invalid.fact + " · " + invalid.error
              : details.slice(0, 2).join(" · ") +
                (count > 2 ? " · +" + (count - 2) + " more" : "")}
          </p>
        </div>
        <div className="mp-actions">
          {stale ? (
            <>
              {models.stale && (
                <Button
                  disabled={pending || models.query.isRefetchError}
                  onClick={models.discard}
                >
                  Use saved selection
                </Button>
              )}
              {schedule.stale && (
                <Button
                  disabled={pending || schedule.query.isRefetchError}
                  onClick={schedule.discard}
                >
                  Reset to saved values
                </Button>
              )}
            </>
          ) : (
            <Button
              variant="ghost"
              aria-label={
                schedule.dirty && !models.dirty
                  ? "Reset to saved values"
                  : "Discard changes"
              }
              disabled={pending}
              onClick={() => {
                if (models.dirty) models.discard();
                if (schedule.dirty) schedule.discard();
              }}
            >
              Discard
            </Button>
          )}
          {needsReview ? (
            <Button
              variant="primary"
              disabled={pending || !!invalid}
              onClick={() => setReview(true)}
            >
              Review changes
            </Button>
          ) : (
            <>
              {schedule.dirty && (!stale || schedule.stale) && schedulerButton}
              {models.stale && modelButton}
            </>
          )}
        </div>
      </div>
      {review && needsReview && (
        <Dialog
          className="ui-dialog ui-panel mp-dialog"
          labelledBy={heading}
          onRequestClose={closeReview}
        >
          <DialogHeader
            id={heading}
            title="Review changes"
            close={{ label: "Close review", onClose: closeReview }}
          />
          {mixed && (
            <p>
              Save models and limits separately. Saving one keeps the other
              draft.
            </p>
          )}
          {!mixed && schedule.saved && (
            <p role="status">Scheduling limits saved.</p>
          )}
          {!mixed && models.saved && <p role="status">Model defaults saved.</p>}
          {schedule.dirty && (
            <div className="mp-review">
              <h3>Parallel limits</h3>
              {limits.map((l) => (
                <div key={l.name}>
                  <div className="mp-diff">
                    <b>{l.fact}</b>
                    <span>
                      {l.saved} → {l.value}
                    </span>
                  </div>
                  {l.drain && (
                    <p className="mp-warn">
                      <Icon name="clock" size={14} />
                      {l.used} in use. Existing work will finish. New work waits
                      until usage falls below {l.value}.
                    </p>
                  )}
                </div>
              ))}
              {schedulerButton}
            </div>
          )}
          {models.dirty && (
            <div
              className="mp-review"
              aria-label="Model changes to save"
              role="group"
            >
              <h3>Models</h3>
              {models.changes.map((c) => (
                <div key={c.label} className="mp-diff">
                  <b>{c.label}</b>
                  <span>
                    {c.before} → {c.after}
                  </span>
                </div>
              ))}
              <p>
                Only new work in projects using server defaults is affected.
                Existing runs, check drafts and prepared evaluations keep their
                choices.
              </p>
              {modelButton}
            </div>
          )}
          <div className="ui-dialog-actions">
            <Button onClick={closeReview}>Back to editing</Button>
          </div>
        </Dialog>
      )}
    </>
  );
}

function Notices({ models, schedule }: Editors) {
  const current = schedule.query.data?.resource;
  return (
    <>
      {schedule.stale && (
        <p className="notice notice-warning" role="alert">
          Scheduler settings changed on the Server. Review the saved values and
          reset this draft before saving.
        </p>
      )}
      {models.stale && (
        <p className="notice notice-warning" role="alert">
          Model settings changed on the server. Your draft is preserved. Use the
          saved selection before editing again.
        </p>
      )}
      {models.error && !models.stale ? (
        <ErrorNotice error={models.error} reconcileWrite />
      ) : null}
      {schedule.error && !schedule.stale ? (
        <ErrorNotice error={schedule.error} reconcileWrite />
      ) : null}
      {models.error && (
        <Button
          variant="ghost"
          disabled={models.query.isFetching}
          onClick={() => void models.query.refetch()}
        >
          Refresh from server
        </Button>
      )}
      {models.saved && (
        <p className="notice notice-success" role="status">
          Model defaults saved for new executions.
        </p>
      )}
      {schedule.saved && current && (
        <p className="notice notice-success" role="status">
          {current.modelLimits["*"] !== undefined
            ? `Saved ${current.modelLimits["*"]} using a model and ${current.maxConcurrentToolRuns} without a model.`
            : "Model and tool limits saved."}
        </p>
      )}
    </>
  );
}

export function ExecutionSettings() {
  const models = useModels();
  const schedule = useScheduling();
  const [help, setHelp] = useState(false);
  const dirty = schedule.dirty || models.dirty;
  const blocker = useBlocker(
    ({ currentLocation, nextLocation }) =>
      dirty && currentLocation.pathname !== nextLocation.pathname,
  );
  useBeforeUnload((e) => {
    if (dirty) {
      e.preventDefault();
      e.returnValue = "";
    }
  });
  return (
    <section className="mp" id="model-selection" aria-labelledby="mp-heading">
      <div className="mp-heading">
        <div>
          <h3 id="mp-heading">Models &amp; parallelism</h3>
          <p>
            Choose the default for new work and set how many steps can use each
            model at once.
          </p>
        </div>
        <Button
          variant="ghost"
          icon={<Icon name="question-circle" size={16} />}
          onClick={() => setHelp(true)}
        >
          How limits work
        </Button>
      </div>
      {help && <LimitsHelp close={() => setHelp(false)} />}
      <QueryView
        query={models.query}
        errorContext="Model selection could not be loaded."
      >
        {() => <Assignment models={models} />}
      </QueryView>
      <section id="workflow-scheduling" aria-labelledby="mp-scheduling">
        <h3 className="ui-visually-hidden" id="mp-scheduling">
          Workflow scheduling
        </h3>
        <QueryView
          query={schedule.query}
          errorContext="Scheduling limits could not be loaded."
        >
          {() => null}
        </QueryView>
        {(models.options.length > 0 || schedule.base) && (
          <ModelCatalog
            key={schedule.base?.resource.catalogDigest}
            models={models}
            schedule={schedule}
          />
        )}
        <SavedSettings models={models} schedule={schedule} />
      </section>
      <Notices models={models} schedule={schedule} />
      {dirty && <Changes models={models} schedule={schedule} />}
      {blocker.state === "blocked" && (
        <AlertDialog
          title="Leave settings?"
          confirmLabel="Leave"
          cancelLabel="Stay"
          onCancel={blocker.reset}
          onConfirm={blocker.proceed}
        >
          Unsaved model and limit changes will be lost.
        </AlertDialog>
      )}
    </section>
  );
}
