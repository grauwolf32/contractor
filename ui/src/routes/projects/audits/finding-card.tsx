import {
  useInfiniteQuery,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import {
  getProjectFindingSource,
  listProjectFindingSourceHistory,
  listProjectFindingSources,
  type ProjectFinding,
} from "../../../api/audits";
import { PublicAPIError } from "../../../api/error";
import { usePublicAPI } from "../../../api/context";
import { RecordedTime } from "../../../app/recorded-time";
import { Button, IconButton } from "../../../ui";
import { Icon } from "../../../app/icon";
import { plural } from "../../../app/format";
import { DecisionMarkdown } from "../../decisions/markdown";
import { FindingCheckHistoryRecord } from "../../issues/finding-check-history";
import type { FindingCheckSelection } from "../../issues/finding-check-command";
import { checkHistoryKey } from "../../issues/finding-check-data";
import { SourceEvidence } from "../../issues/evidence-panel";
import "../../issues/issues.css";
import { ExactArtifactLink } from "./shared";

function SourceHistory({
  projectId,
  receiptId,
  findingId,
  onCheck,
}: {
  projectId: string;
  receiptId: string;
  findingId: string;
  onCheck: (selection: FindingCheckSelection) => void;
}) {
  const api = usePublicAPI();
  const client = useQueryClient();
  const key = checkHistoryKey(projectId, receiptId);
  const [opened, setOpened] = useState(() => new Set<string>());
  const refresh = () => client.resetQueries({ queryKey: key, exact: true });
  const records = useInfiniteQuery({
    queryKey: key,
    staleTime: Infinity,
    // Checks can finish while this history view is unmounted.
    refetchOnMount: "always",
    refetchOnWindowFocus: false,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) =>
      listProjectFindingSourceHistory(
        api,
        projectId,
        receiptId,
        pageParam === undefined ? {} : { cursor: pageParam },
        signal,
      ),
    getNextPageParam: (last) =>
      last.page.hasMore ? last.page.nextCursor : undefined,
    retry: false,
  });
  const stale =
    records.error instanceof PublicAPIError && records.error.status === 409;
  return (
    <section>
      <header className="issues-source-heading">
        <h4>Source history and check results</h4>
        <IconButton
          label="Refresh history"
          icon={<Icon name="refresh" size={14} />}
          size="xs"
          disabled={records.isFetching}
          onClick={() => void refresh()}
        />
      </header>
      {records.error === null ? null : (
        <p role="alert">
          History could not be loaded: {records.error.message}{" "}
          <Button size="xs" onClick={() => void refresh()}>
            Retry
          </Button>
        </p>
      )}
      {records.isPending ? <p role="status">Loading history…</p> : null}
      {records.isSuccess &&
        !records.hasNextPage &&
        records.data.pages.every((page) => page.items.length === 0) && (
          <p className="ui-caption">No history recorded for this source.</p>
        )}
      <ul className="issues-history-records">
        {!stale &&
          records.data?.pages
            .flatMap((page) => page.items)
            .map((record) => {
              const identity = `${record.artifact.namespace}/${record.artifact.name}@${record.artifact.revision}`;
              return (
                <li key={identity}>
                  <FindingCheckHistoryRecord
                    record={record}
                    open={opened.has(identity)}
                    onOpenChange={(open) =>
                      setOpened((before) => {
                        const after = new Set(before);
                        if (open) after.add(identity);
                        else after.delete(identity);
                        return after;
                      })
                    }
                    projectId={projectId}
                    findingId={findingId}
                    receiptId={receiptId}
                    onCheck={onCheck}
                  />
                </li>
              );
            })}
      </ul>
      {!stale && records.hasNextPage ? (
        <Button
          size="xs"
          disabled={records.isFetchingNextPage}
          onClick={() => void records.fetchNextPage()}
        >
          More history
        </Button>
      ) : null}
    </section>
  );
}
function SourceDetail({
  projectId,
  receiptId,
  findingId,
  onCheck,
}: {
  projectId: string;
  receiptId: string;
  findingId: string;
  onCheck: (selection: FindingCheckSelection) => void;
}) {
  const api = usePublicAPI();
  const source = useQuery({
    queryKey: ["project-findings", projectId, "sources", receiptId],
    queryFn: ({ signal }) =>
      getProjectFindingSource(api, projectId, receiptId, signal),
    retry: false,
  });
  if (source.error !== null)
    return (
      <p role="alert">
        Source could not be loaded: {source.error.message}{" "}
        <Button size="xs" onClick={() => void source.refetch()}>
          Retry
        </Button>
      </p>
    );
  if (source.data === undefined) return <p role="status">Loading source…</p>;
  const value = source.data;
  return (
    <div className="issues-source-claim">
      <h4>{value.document.title}</h4>
      <DecisionMarkdown source={value.document.description} />
      <p className="ui-caption">
        Run {value.origin.runId}
        {value.origin.runDeleted ? " · Run deleted" : ""} ·{" "}
        {value.origin.workflow.name}@{value.origin.workflow.version}
      </p>
      {value.origin.scan === undefined ? null : (
        <p className="ui-caption">
          Original scan:{" "}
          <Link to={`/runs/${encodeURIComponent(value.origin.scan.runId)}`}>
            {value.origin.scan.runId}
          </Link>{" "}
          · {value.origin.scan.stageExecutionId}
        </p>
      )}
      {value.origin.audit === undefined ? null : (
        <p className="ui-caption">
          Original check:{" "}
          <Link
            to={`/projects/${encodeURIComponent(projectId)}/audits/${encodeURIComponent(value.origin.audit.auditId)}${value.origin.audit.taskId ? `/work?task=${encodeURIComponent(value.origin.audit.taskId)}` : ""}`}
          >
            {value.origin.audit.auditId}
          </Link>
        </p>
      )}
      {value.projectProposal === undefined ? (
        <p role="alert">The Project source material is unavailable.</p>
      ) : (
        <ExactArtifactLink
          projectId={projectId}
          artifact={value.projectProposal}
          projectReadable
          label="Original claim"
        />
      )}
      {value.origin.audit?.hypothesisSnapshot === undefined ? null : (
        <ExactArtifactLink
          projectId={projectId}
          artifact={value.origin.audit.hypothesisSnapshot}
          projectReadable
          label={
            value.origin.audit.hypothesis === undefined
              ? "Source assertion"
              : `Source assertion · revision ${value.origin.audit.hypothesis.revision}`
          }
        />
      )}
      <div className="issues-check-actions">
        {(["http", "source"] as const).map((method) => (
          <Button
            key={method}
            size="sm"
            onClick={() =>
              onCheck({
                method,
                receiptId,
                title: value.document.title,
                assertion: value.document.title,
                materials: [
                  ...(value.projectProposal ? [value.projectProposal.ref] : []),
                  ...(value.projectEvidence?.map((e) => e.ref) ?? []),
                ],
              })
            }
          >
            {method === "http" ? "Validate on target" : "Validate in sources"}
          </Button>
        ))}
        {value.projectProposal &&
          value.origin.workflow.name === "source-findings-review" &&
          value.origin.workflow.version === "1" && (
            <Button
              size="sm"
              onClick={() =>
                onCheck({
                  method: "source",
                  receiptId,
                  title: value.document.title,
                  assertion: value.document.title,
                  baseline: value.projectProposal!.ref,
                  materials: [
                    value.projectProposal!.ref,
                    ...(value.projectEvidence?.map((e) => e.ref) ?? []),
                  ],
                })
              }
            >
              Retest source discovery
            </Button>
          )}
      </div>
      <SourceEvidence source={value} />
      <SourceHistory
        projectId={projectId}
        findingId={findingId}
        receiptId={receiptId}
        onCheck={onCheck}
      />
    </div>
  );
}
export function FindingSources({
  finding,
  onCheck,
}: {
  finding: ProjectFinding;
  onCheck: (selection: FindingCheckSelection) => void;
}) {
  const api = usePublicAPI();
  const [selected, setSelected] = useState(finding.firstReceiptId);
  const client = useQueryClient();
  const key = [
    "project-findings",
    finding.projectId,
    finding.findingId,
    "sources",
  ];
  const refresh = () => client.resetQueries({ queryKey: key, exact: true });
  const sources = useInfiniteQuery({
    queryKey: key,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) =>
      listProjectFindingSources(
        api,
        finding.projectId,
        finding.findingId,
        pageParam === undefined ? {} : { cursor: pageParam },
        signal,
      ),
    getNextPageParam: (last) =>
      last.page.hasMore ? last.page.nextCursor : undefined,
    retry: false,
  });
  const stale =
    sources.error instanceof PublicAPIError && sources.error.status === 409;
  return (
    <section className="issues-source-history" aria-label="Independent sources">
      <header className="issues-source-heading">
        <h3>Independent sources</h3>
        <IconButton
          label="Refresh sources"
          icon={<Icon name="refresh" size={14} />}
          size="xs"
          disabled={sources.isFetching}
          onClick={() => void refresh()}
        />
      </header>
      <p className="ui-caption">
        Sources and check results keep their own evidence. They do not change
        the current analyst assessment.
      </p>
      {sources.error === null ? null : (
        <p role="alert">
          Sources could not be loaded: {sources.error.message}{" "}
          <Button size="xs" onClick={() => void refresh()}>
            Retry
          </Button>
        </p>
      )}
      <ul className="issues-source-choices">
        {!stale &&
          sources.data?.pages
            .flatMap((page) => page.items)
            .map((source) => (
              <li key={source.receiptId}>
                <Button
                  size="xs"
                  onClick={() => setSelected(source.receiptId)}
                  aria-pressed={source.receiptId === selected}
                >
                  <strong>{source.origin.workflow.name}</strong>
                  <span className="ui-caption">
                    <RecordedTime value={source.createdAt} /> ·{" "}
                    {plural(source.evidenceCount, "evidence file")}
                  </span>
                </Button>
              </li>
            ))}
      </ul>
      {!stale && sources.hasNextPage ? (
        <Button
          size="xs"
          disabled={sources.isFetchingNextPage}
          onClick={() => void sources.fetchNextPage()}
        >
          More sources
        </Button>
      ) : null}
      <SourceDetail
        key={selected}
        projectId={finding.projectId}
        receiptId={selected}
        findingId={finding.findingId}
        onCheck={onCheck}
      />
    </section>
  );
}
