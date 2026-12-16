import { AnswerDeadline } from "../../app/answer-deadline";
import { useState, type ReactNode } from "react";
import { Link } from "react-router";

import { REPORT_WINDOW_SIZE } from "../../api/cross-project";
import { Icon } from "../../app/icon";
import { RecordedTime } from "../../app/recorded-time";
import { checkStateLabel } from "../../app/vocabulary";
import {
  Button,
  IconButton,
  Kbd,
  ListPane,
  ListRow,
  ListSection,
  ProgressSegments,
  StatusGlyph,
  type ListNavigationContainerProps,
  type StatusTone,
} from "../../ui";
import { describeStopReason } from "../../modules/checks/stop-reason";
import { deriveRunTriage } from "../runs/triage";
import type { RunList } from "./data";
import {
  count as sectionCount,
  scopedSearch,
  type QueueView as InboxData,
  type Scope,
} from "./today-model";
import { IssueMeta, Order, QueueTools, type ChangeScope } from "./today";
import {
  runTime,
  type InboxRow,
  type InboxRowOf,
  type InboxSectionId,
} from "./model";
import {
  checkName,
  checkProgress,
  checkTypeLabel,
  excerpt,
  FAILED_RUNS_PATH,
  gapsTitle,
  primaryOutput,
  SECTIONS,
  SUCCEEDED_RUNS_PATH,
} from "./present";
import { formatNumber, plural } from "../../app/format";

const UNAVAILABLE = "Some of this could not be loaded. Try again above.";

function SectionJumps() {
  return (
    <nav aria-label="Inbox sections" className="inbox-jumps">
      {Object.entries(SECTIONS).map(([id, section]) => (
        <Button
          key={id}
          variant="ghost"
          size="xs"
          aria-label={`Jump to ${section.title}`}
          onClick={() => {
            const heading = document.getElementById(`inbox-${id}`);
            heading?.focus({ preventScroll: true });
            heading?.scrollIntoView?.({ block: "start" });
          }}
        >
          {section.title}
        </Button>
      ))}
    </nav>
  );
}

/** Called when the user clicks a row, before its link selects the item. */
type ChooseRow = (row: InboxRow) => void;

/**
 * The row's link (the item in the URL), its selected state and the click
 * that tells the page which row was chosen: a check can be listed twice.
 */
function rowControl(
  row: InboxRow,
  selected: boolean,
  onChoose: ChooseRow,
  scope: Scope,
) {
  return {
    to: { pathname: "/", search: scopedSearch(scope, row) },
    selected,
    onSelect: () => onChoose(row),
  };
}

/** The status word of a row's meta line: the glyph is decorative. */
function State({ children }: { children: ReactNode }) {
  return <strong className="inbox-row-state">{children}</strong>;
}

function Project({ name }: { name: string }) {
  return <span className="inbox-row-project">{name}</span>;
}

interface RowProps<T extends InboxRow["type"]> {
  row: InboxRowOf<T>;
  selected: boolean;
  onChoose: ChooseRow;
  data: InboxData;
}

function IssueRow({ row, selected, onChoose, data }: RowProps<"issue">) {
  return (
    <ListRow
      {...rowControl(row, selected, onChoose, data.scope)}
      title={row.issue.finding.title}
      meta={<IssueMeta row={row} now={data.now} />}
    />
  );
}

const CHECK_GLYPHS: Readonly<
  Record<InboxRowOf<"check">["reason"], StatusTone>
> = {
  paused: "warning",
  failed: "blocked",
  gaps: "partial",
  running: "progress",
  finished: "done",
};

function CheckRow({ row, selected, onChoose, data }: RowProps<"check">) {
  const { project, audit } = row.check;
  const glyph = <StatusGlyph tone={CHECK_GLYPHS[row.reason]} />;
  const state = checkStateLabel(audit.state).label;
  switch (row.reason) {
    case "paused":
    case "failed": {
      const stop = describeStopReason(audit);
      const reason =
        stop === null
          ? undefined
          : (stop.label ??
            (stop.message.trim() === ""
              ? undefined
              : excerpt(stop.message, 80)));
      return (
        <ListRow
          {...rowControl(row, selected, onChoose, data.scope)}
          glyph={glyph}
          title={checkName(row.check)}
          meta={[
            <State key="state">{state}</State>,
            reason,
            <RecordedTime
              key="time"
              value={
                row.reason === "paused"
                  ? (audit.pausedAt ?? audit.updatedAt)
                  : (audit.finishedAt ?? audit.updatedAt)
              }
            />,
          ]}
        />
      );
    }
    case "gaps":
      return (
        <ListRow
          {...rowControl(row, selected, onChoose, data.scope)}
          glyph={glyph}
          title={gapsTitle(row.workspace?.gaps ?? 0)}
          meta={[
            <Project key="project" name={project.name} />,
            checkTypeLabel(audit),
            state,
          ]}
        />
      );
    case "running": {
      const progress =
        row.workspace === undefined ? undefined : checkProgress(row.workspace);
      return (
        <ListRow
          {...rowControl(row, selected, onChoose, data.scope)}
          glyph={glyph}
          title={checkName(row.check)}
          meta={[
            progress?.summary,
            audit.state === "finalizing" || progress === undefined
              ? state
              : undefined,
          ]}
        >
          {progress === undefined || progress.total === 0 ? null : (
            <div className="inbox-row-progress">
              <ProgressSegments
                size="sm"
                label={progress.label}
                segments={progress.segments}
              />
            </div>
          )}
        </ListRow>
      );
    }
    case "finished":
      return (
        <ListRow
          {...rowControl(row, selected, onChoose, data.scope)}
          glyph={glyph}
          title={`${project.name} check finished`}
          meta={[
            checkTypeLabel(audit),
            <RecordedTime
              key="time"
              value={audit.finishedAt ?? audit.updatedAt}
            />,
          ]}
        />
      );
  }
}

function ReportRow({ row, selected, onChoose, data }: RowProps<"report">) {
  const { project, audit } = row.report;
  return (
    <ListRow
      {...rowControl(row, selected, onChoose, data.scope)}
      glyph={<StatusGlyph tone="done" />}
      title={`${project.name} report is ready`}
      meta={[
        checkTypeLabel(audit),
        <RecordedTime key="time" value={audit.finishedAt ?? audit.updatedAt} />,
      ]}
    />
  );
}

/** The failure cause in the Server's words, or why it is not shown. */
function failureCause(row: InboxRowOf<"run">, data: InboxData) {
  if (row.status === undefined)
    return data.runStatuses.failed.has(row.run.runId)
      ? "The cause could not be loaded"
      : undefined;
  const issue = deriveRunTriage(row.status).issue;
  return issue === undefined
    ? "No cause was reported"
    : excerpt(issue.message, 120);
}

function RunRow({ row, selected, onChoose, data }: RowProps<"run">) {
  const { run } = row;
  const project =
    run.projectId === undefined
      ? undefined
      : data.projectNames.get(run.projectId);
  let tone: StatusTone;
  let detail: ReactNode[];
  let note: string | undefined;
  if (row.reason === "answer") {
    tone = "review";
    detail = [
      <State key="state">Needs answer</State>,
      row.expiresAt && (
        <AnswerDeadline key="deadline" expiresAt={row.expiresAt} />
      ),
    ];
  } else if (row.reason === "model") {
    tone = "warning";
    detail = [<State key="state">Retrying the model connection</State>];
  } else if (row.reason === "failed") {
    tone = "blocked";
    detail = [<State key="state">Failed</State>];
    note = failureCause(row, data);
  } else {
    tone = "done";
    const primary = primaryOutput(
      run,
      row.status,
      data.runStatuses.failed.has(run.runId),
      data.workflowOutputs,
    );
    detail = [
      primary.state === "present"
        ? `Primary result: ${primary.slot}`
        : primary.state === "missing"
          ? `Primary result ${primary.slot} is missing`
          : primary.state === "none"
            ? "No primary result declared"
            : undefined,
    ];
  }
  return (
    <ListRow
      {...rowControl(row, selected, onChoose, data.scope)}
      glyph={<StatusGlyph tone={tone} />}
      title={run.workflow}
      clamp={1}
      meta={[
        ...detail,
        project ?? row.projectName,
        !row.expiresAt && <RecordedTime key="time" value={runTime(run)} />,
      ]}
    >
      {note === undefined ? null : <p className="inbox-row-note">{note}</p>}
    </ListRow>
  );
}

interface Selection {
  /** The selected row; a check listed twice is selected in one of them. */
  selected: InboxRow | undefined;
  onChoose: ChooseRow;
}

function InboxListRow({
  row,
  selected: current,
  onChoose,
  data,
}: Selection & { row: InboxRow; data: InboxData }) {
  const selected =
    current !== undefined &&
    row.key === current.key &&
    row.section === current.section;
  const props = { selected, onChoose, data };
  switch (row.type) {
    case "issue":
      return <IssueRow row={row} {...props} />;
    case "check":
      return <CheckRow row={row} {...props} />;
    case "report":
      return <ReportRow row={row} {...props} />;
    case "run":
      return <RunRow row={row} {...props} />;
  }
}

/** A note or link under a section's rows. */
function More({ children }: { children: ReactNode }) {
  return <li className="inbox-more">{children}</li>;
}

function Section({
  id,
  rows,
  selection,
  data,
  empty,
  children,
}: {
  id: InboxSectionId;
  rows: readonly InboxRow[];
  selection: Selection;
  data: InboxData;
  /** Nothing to list, not even the rows in `children`. */
  empty: boolean;
  /** Rows that are not items, notes and links after the rows. */
  children?: ReactNode;
}) {
  if (data.scope.group && data.scope.group !== id) return null;
  const section = SECTIONS[id];
  const pending = data.pending[id];
  return (
    <ListSection
      title={
        <span tabIndex={-1} id={`inbox-${id}`}>
          {section.title}
        </span>
      }
      count={pending && rows.length === 0 ? undefined : sectionCount(data, id)}
    >
      {rows.map((row) => (
        <InboxListRow
          key={`${row.section}:${row.key}`}
          row={row}
          {...selection}
          data={data}
        />
      ))}
      {!empty ? null : (
        <li className="inbox-section-empty">
          {pending
            ? "Loading…"
            : data.unavailable[id]
              ? UNAVAILABLE
              : data.limited[id]
                ? "No matches in the loaded items."
                : data.scope.query || data.scope.project || data.scope.group
                  ? "No matching items."
                  : section.empty}
        </li>
      )}
      {children}
    </ListSection>
  );
}

/** Creation order cannot establish the last completion time across pages. */
function runsLeftOut(
  { recent, query }: RunList,
  one: string,
  many: string,
): string {
  const more = query.data?.page.hasMore;
  if (recent.hidden > 0)
    return `${formatNumber(recent.hidden)}${more ? "+" : ""} more ${recent.hidden === 1 && !more ? one : many} in the last 7 days. `;
  return more ? "Only the first page was checked. " : "";
}

function UnblockMore({ data }: { data: InboxData }) {
  const activeMore = data.activeRuns.data?.page.hasMore;
  const hidden = data.model.hiddenWaiting;
  return (
    <>
      {activeMore || hidden > 0 ? (
        <More>
          {hidden > 0
            ? `${formatNumber(hidden)}${activeMore ? "+" : ""} more waiting for a retry. `
            : "Only the first page of active Runs was checked. "}
          <Link to="/runs">See all active Runs</Link>
        </More>
      ) : null}
      {data.failedRuns.recent.shown.length > 0 ||
      data.failedRuns.query.data?.page.hasMore ? (
        <More>
          {runsLeftOut(data.failedRuns, "failed Run", "failed Runs")}
          <Link to={FAILED_RUNS_PATH}>See all failed Runs</Link>
        </More>
      ) : null}
    </>
  );
}

function ReadyMore({ data }: { data: InboxData }) {
  const { model } = data;
  return (
    <>
      {data.moreReportCandidates ? (
        <More>
          This list covers the first {REPORT_WINDOW_SIZE} recent checks.{" "}
          <Link to="/reports">See all reports</Link>
          {" · "}
          <Link to="/checks">See all checks</Link>
        </More>
      ) : model.hiddenReports === 0 ? null : (
        <More>
          {plural(model.hiddenReports, "more report", "more reports")}.{" "}
          <Link to="/reports">See all reports</Link>
        </More>
      )}
      {data.moreReportCandidates || model.hiddenFinishedChecks === 0 ? null : (
        <More>
          {plural(
            model.hiddenFinishedChecks,
            "more finished check",
            "more finished checks",
          )}
          . <Link to="/checks">See all checks</Link>
        </More>
      )}
      {data.succeededRuns.recent.shown.length === 0 &&
      !data.succeededRuns.query.data?.page.hasMore ? null : (
        <More>
          {runsLeftOut(data.succeededRuns, "finished Run", "finished Runs")}
          <Link to={SUCCEEDED_RUNS_PATH}>See all finished Runs</Link>
        </More>
      )}
    </>
  );
}

function ActiveRunsRow({ data }: { data: InboxData }) {
  const page = data.activeRuns.data;
  if (page === undefined || !data.active.length) return null;
  const single = data.active.length === 1 && !page.page.hasMore;
  return (
    <ListRow
      to="/runs"
      glyph={<StatusGlyph tone="progress" />}
      title={
        single
          ? "1 Run in progress"
          : `${data.active.length}${page.page.hasMore ? "+" : ""} Runs in progress`
      }
      meta="Follow them in Runs"
    />
  );
}

interface InboxListProps extends Selection {
  data: InboxData;
  subtitle: string;
  change: ChangeScope;
  containerProps: ListNavigationContainerProps;
}

/** The list pane: title, notices, the four sections and key hints. */
export function InboxList({
  data,
  subtitle,
  change,
  selected,
  onChoose,
  containerProps,
}: InboxListProps) {
  const { model } = data;
  const [retrying, setRetrying] = useState(false);
  const paused = data.queue.data?.paused === true;
  const activeRuns = data.active.length;
  const firstQuestion = model.questions[0];
  const selection: Selection = { selected, onChoose };
  function retry() {
    setRetrying(true);
    void data.retry().finally(() => setRetrying(false));
  }
  return (
    <ListPane
      header={
        <div className="td-side">
          <div className="td-line">
            <h1>Inbox</h1>
            <Order scope={data.scope} change={change} />
            <IconButton
              className="inbox-refresh"
              size="xs"
              variant="ghost"
              label="Refresh"
              icon={<Icon name="refresh" />}
              pending={retrying}
              onClick={retry}
            />
          </div>
          {(!model.order.length || data.incomplete || data.summary.truncated) &&
            !data.scope.query &&
            !data.scope.project &&
            !data.scope.group && <p>{subtitle}</p>}
          {firstQuestion && (
            <Link
              className="inbox-question-count"
              to={scopedSearch(data.scope, firstQuestion)}
              onClick={() => onChoose(firstQuestion)}
            >
              <StatusGlyph tone="review" />
              {model.questions.length === 1
                ? "1 Run needs an answer"
                : model.questions.length + " Runs need answers"}
            </Link>
          )}
          <QueueTools data={data} change={change} selected={!!selected} />
        </div>
      }
      toolbar={data.scope.group ? undefined : <SectionJumps />}
      footer={
        <>
          <span className="inbox-keys">
            <Kbd>J</Kbd>
            <Kbd>K</Kbd> move
          </span>
          <span className="inbox-keys">
            <Kbd>Enter</Kbd> open
          </span>
          <span className="inbox-keys">
            <Kbd>C</Kbd>
            <Kbd>R</Kbd>
            <Kbd>E</Kbd> decide in place
          </span>
        </>
      }
    >
      {paused ? (
        // S18 drain semantics: no Run of the owner, running ones included,
        // is admitted to its next stage; idle slots do not change that.
        <div className="inbox-notice" data-tone="warning" role="status">
          <StatusGlyph tone="warning" />
          <p>
            Queue admission is paused: your Runs, including running ones, start
            no new stages until you resume it in Runs. Idle Runtime slots do not
            bypass the pause. <Link to="/runs">Open Runs</Link>
          </p>
        </div>
      ) : null}
      {data.incomplete ? (
        <div className="inbox-notice" role="status">
          <StatusGlyph tone="info" />
          <p>
            Some projects, checks or Runs could not be read, so the Inbox may be
            incomplete.{" "}
            <Button
              size="xs"
              pending={retrying}
              pendingLabel="Retrying…"
              onClick={retry}
            >
              Retry
            </Button>
          </p>
        </div>
      ) : null}
      {data.checks.truncated || data.issues.truncated ? (
        <p className="ui-caption inbox-list-note">
          There are more checks, possible issues or decisions than the Inbox can
          read at once, so it is incomplete.
        </p>
      ) : null}
      <div className="inbox-sections" {...containerProps}>
        <Section
          id="decide"
          rows={model.decide}
          selection={selection}
          data={data}
          empty={model.decide.length === 0}
        />
        <Section
          id="unblock"
          rows={model.unblock}
          selection={selection}
          data={data}
          empty={model.unblock.length === 0}
        >
          <UnblockMore data={data} />
        </Section>
        <Section
          id="ready"
          rows={model.ready}
          selection={selection}
          data={data}
          empty={model.ready.length === 0}
        >
          <ReadyMore data={data} />
        </Section>
        <Section
          id="running"
          rows={model.running}
          selection={selection}
          data={data}
          empty={model.running.length === 0 && activeRuns === 0}
        >
          <ActiveRunsRow data={data} />
        </Section>
      </div>
    </ListPane>
  );
}
