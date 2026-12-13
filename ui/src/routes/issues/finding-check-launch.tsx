import { useId, useState } from "react";
import { Link } from "react-router";
import { Dialog, DialogHeader } from "../../app/dialog";
import { ErrorNotice } from "../../app/error-notice";
import { Button, Field, TechnicalDetails } from "../../ui";
import { stringRule } from "../../api/contract";
import { isTerminalRunState } from "../../api/runs";
import type { FindingCheckLaunch } from "./finding-check-command";
import { FindingSourcePicker } from "./finding-source-picker";
const assertionRule = stringRule("FindingCheck", "properties", "assertion");

export function FindingCheckLauncher({
  control,
  projectId,
}: {
  control: FindingCheckLaunch;
  projectId: string;
}) {
  const id = useId();
  const [choosingSource, setChoosingSource] = useState(false);
  const c = control,
    s = c.selection;
  const close = () => {
    setChoosingSource(false);
    c.close();
  };
  const budget = c.context.budget;
  const role =
    c.context.credential?.kind === "http-origin-basic@1"
      ? "Basic authentication"
      : c.context.credential?.kind === "http-origin-bearer@1"
        ? "Bearer authentication"
        : "No configured authentication";
  const error = c.project.error ?? c.workflow.error ?? c.policy.error;
  const ready =
    c.frozen ||
    ((c.sourceMethod ? !!s?.source : !!c.project.data?.httpTarget) &&
      !!c.workflow.data &&
      !!c.policy.data &&
      !!c.context.executor &&
      error === null &&
      !c.stale &&
      !!s &&
      assertionRule.test(s.assertion));
  return (
    <>
      {c.runId && (
        <section
          aria-label="Finding check execution"
          className="issues-check-panel"
        >
          <p>
            <Link to={`/runs/${encodeURIComponent(c.runId)}`}>
              Open check execution
            </Link>{" "}
            · {c.run.data ? c.run.data.state : "Execution status unavailable"}
          </p>
          <p className="ui-caption">
            Execution state is separate from the accepted conclusion and analyst
            assessment.
          </p>
          {c.run.error && (
            <ErrorNotice
              error={c.run.error}
              onRetry={() => void c.run.refetch()}
            />
          )}
          {c.cancellation.error && <ErrorNotice error={c.cancellation.error} />}
          {c.run.data && !isTerminalRunState(c.run.data.state) && (
            <Button
              size="xs"
              disabled={
                c.run.data.state === "cancelling" || c.cancellation.isPending
              }
              onClick={() => c.cancellation.mutate(c.runId!)}
            >
              {c.run.data.state === "cancelling"
                ? "Cancellation requested"
                : "Stop check"}
            </Button>
          )}
        </section>
      )}
      {!c.open || !s ? null : (
        <Dialog
          className="ui-dialog issues-check-dialog"
          labelledBy={id}
          onRequestClose={close}
        >
          <DialogHeader
            id={id}
            title={
              c.sourceMethod
                ? s.baseline
                  ? "Retest in sources"
                  : "Validate in sources"
                : s.baseline
                  ? "Retest on target"
                  : "Validate on target"
            }
            close={{ label: "Close check setup", onClose: close }}
          />
          <p>
            Selected source: <strong>{s.title}</strong>
          </p>
          {s.conditions && (
            <>
              <h3>Baseline conditions</h3>
              <ul>
                {s.conditions.map((v, i) => (
                  <li key={i}>{v}</li>
                ))}
              </ul>
            </>
          )}
          <Field
            label="Assertion to check"
            required
            hint="Keep the endpoint, identity and preconditions explicit."
            error={
              !assertionRule.test(s.assertion)
                ? "Enter a bounded assertion within the Finding check limit."
                : undefined
            }
          >
            {(input) => (
              <textarea
                {...input}
                rows={4}
                value={s.assertion}
                disabled={c.frozen || !!s.baseline}
                onChange={(e) => c.setAssertion(e.target.value)}
              />
            )}
          </Field>
          {c.sourceMethod ? (
            <>
              <p>
                Source archive:{" "}
                {s.source
                  ? `${s.source.namespace}/${s.source.name}@${s.source.revision}`
                  : "Choose an exact source version"}
              </p>
              {s.baselineSource && (
                <p>
                  Baseline source: {s.baselineSource.namespace}/
                  {s.baselineSource.name}@{s.baselineSource.revision}
                </p>
              )}
              <Button
                disabled={c.frozen}
                onClick={() => setChoosingSource(true)}
              >
                Choose source version
              </Button>
              <p>
                Method: source analysis with one isolated source reviewer. No
                live requests or historical sessions are used.
              </p>
            </>
          ) : (
            <>
              <p>
                Target:{" "}
                <strong>{c.context.target ?? "No target configured"}</strong>
              </p>
              <p>
                Identity: {role}. A new session is used; historical cookies and
                credentials are not copied.
              </p>
              <p>
                Method:{" "}
                {s.baseline
                  ? "Repeat the selected HTTP check"
                  : "HTTP validation"}
                . Executor: one isolated HTTP worker.
              </p>
            </>
          )}
          <p>Profile version {c.context.profile?.version ?? "unavailable"}.</p>
          <p>
            Budget:{" "}
            {budget && "model" in budget
              ? `${budget.maxModelCalls ?? "Server default"} model calls · ${budget.maxToolCalls ?? "Server default"} tool calls · ${budget.maxTotalTokens ?? "Server default"} total tokens`
              : "Loading configured model policy…"}
          </p>
          <p className="ui-caption">
            Deployment, source and role mapping are unverified until checked. A
            matching URL or a negative probe does not establish a fix. The
            result will not change the analyst assessment.
          </p>
          <p className="ui-caption">
            The current configuration is resolved again by the Server at
            admission; the saved launch record is authoritative.
          </p>
          <Link
            to={`/projects/${encodeURIComponent(projectId)}/${c.sourceMethod ? "artifacts" : "settings"}`}
          >
            {c.sourceMethod
              ? "Review Project source materials"
              : "Review the Project target and identity"}
          </Link>
          {error && (
            <ErrorNotice
              error={error}
              context="Current check prerequisites are unavailable."
              onRetry={() => {
                void c.project.refetch();
                void c.workflow.refetch();
                if (c.context.worker?.modelPolicy) void c.policy.refetch();
              }}
            />
          )}
          {c.workflow.data && !c.context.worker?.modelPolicy && (
            <p role="alert">
              This profile has no compatible validator or model policy. Review
              its published configuration.
            </p>
          )}
          {c.refresh.error && (
            <ErrorNotice
              error={c.refresh.error}
              context="Selection could not be refreshed."
            />
          )}
          {!c.sourceMethod && !c.context.target && !c.project.isPending && (
            <p role="alert">
              Configure a Project HTTP target before starting this check.
            </p>
          )}
          {c.launch.error && (
            <ErrorNotice
              error={c.launch.error}
              context="Check launch was not confirmed. Retry resolves the same request."
            />
          )}
          {(c.stale || c.permanent) && (
            <p role="alert">
              The selection may be stale or unsupported. Refresh it and review
              before making a new request.{" "}
              <Button
                size="xs"
                pending={c.refresh.isPending}
                disabled={c.frozen && !c.permanent}
                onClick={() => c.refresh.mutate()}
              >
                Refresh selection
              </Button>
            </p>
          )}
          <TechnicalDetails>
            <p>
              {c.context.profile?.name}@{c.context.profile?.version} · revision{" "}
              {s.revision}
            </p>
            <pre>
              {JSON.stringify(
                {
                  receipt: s.receiptId,
                  source: s.source,
                  materials: s.materials,
                  executor: c.context.executor,
                  modelPolicy: c.context.worker?.modelPolicy,
                  baseline: s.baseline,
                  credential: c.context.credential,
                },
                null,
                2,
              )}
            </pre>
          </TechnicalDetails>
          <div className="issues-check-actions">
            <Button
              onClick={c.submit}
              pending={c.launch.isPending}
              disabled={!ready || c.launch.isPending || !!c.permanent}
            >
              {c.frozen
                ? "Resolve original request"
                : s.baseline
                  ? "Start retest"
                  : "Start validation"}
            </Button>
            <Button variant="ghost" onClick={close}>
              Close
            </Button>
          </div>
        </Dialog>
      )}
      {c.open && c.sourceMethod && choosingSource && (
        <FindingSourcePicker
          projectId={projectId}
          onSelect={(ref) => {
            c.setSource(ref);
            setChoosingSource(false);
          }}
          onClose={() => setChoosingSource(false)}
        />
      )}
    </>
  );
}
