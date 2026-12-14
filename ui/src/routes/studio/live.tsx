import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import {
  AUDIT_ID_PATTERN,
  auditPollInterval,
  getAudit,
  type Audit,
} from "../../api/audits";
import { useAllChecks } from "../../api/cross-project";
import { auditProfileLabel } from "../../modules/checks/labels";
import { formatShortDateTime } from "../../app/format";
import { usePublicAPI } from "../../api/context";
import { queryKeys } from "../../api/query-keys";
import { pollInterval } from "../../app/polling";
import { QueryView } from "../../app/query-view";
import { Button, Facts, Field } from "../../ui";
import type { Draft } from "./document";

/** The live view reads the common owner state; tasks/results open in the check. */
export function StudioLive({
  initialAudit,
}: {
  initialAudit: string;
  draft: Draft;
}) {
  const api = usePublicAPI();
  const list = useAllChecks();
  const [search, setSearch] = useState("");
  const matches = list.checks.filter(({ audit, project }) =>
    [
      auditProfileLabel(audit),
      audit.auditId,
      audit.scope.objective,
      project.name,
    ]
      .join(" ")
      .toLowerCase()
      .includes(search.trim().toLowerCase()),
  );
  const [input, setInput] = useState(initialAudit);
  const [auditId, setAuditId] = useState(
    AUDIT_ID_PATTERN.test(initialAudit) ? initialAudit : "",
  );
  const query = useQuery({
    queryKey: queryKeys.audits.detail(auditId),
    enabled: auditId !== "",
    queryFn: ({ signal }) => getAudit(api, auditId, signal),
    refetchInterval: pollInterval<Audit>({
      interval: 1000,
      settled: (audit) => auditPollInterval([audit]) === false,
    }),
  });
  return (
    <div className="ui-stack studio-live">
      <Field label="Find a check">
        {(control) => (
          <input
            {...control}
            type="search"
            placeholder="Project or check name"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        )}
      </Field>
      <Field label="Recent checks">
        {(control) => (
          <select
            className="studio-live-select"
            {...control}
            value={
              matches.some((c) => c.audit.auditId === auditId) ? auditId : ""
            }
            onChange={(e) => {
              setInput(e.target.value);
              setAuditId(e.target.value);
            }}
          >
            <option value="">
              {list.isPending
                ? "Loading checks…"
                : matches.length
                  ? "Choose a check"
                  : "No matching checks"}
            </option>
            {matches.map(({ project, audit }) => (
              <option key={audit.auditId} value={audit.auditId}>
                {project.name} · {auditProfileLabel(audit)} ·{" "}
                {formatShortDateTime(audit.createdAt)} ·{" "}
                {audit.auditId.slice(-6)}
              </option>
            ))}
          </select>
        )}
      </Field>
      {(list.partial || list.truncated || list.error) && (
        <p role="status">
          Some checks are missing. Enter a check ID or{" "}
          <Button size="sm" onClick={() => void list.refetch()}>
            Retry
          </Button>
        </p>
      )}
      <div className="ui-toolbar">
        <Field label="Check ID">
          {(control) => (
            <input
              {...control}
              value={input}
              onChange={(event) => setInput(event.target.value)}
            />
          )}
        </Field>
        <Button
          disabled={!AUDIT_ID_PATTERN.test(input)}
          onClick={() => setAuditId(input)}
        >
          Load check
        </Button>
      </div>
      {auditId === "" ? (
        <p>Select a check to read its current state.</p>
      ) : (
        <QueryView query={query} loading={<p role="status">Loading check…</p>}>
          {(audit) => (
            <>
              <Facts
                items={[
                  { term: "State", value: audit.state },
                  { term: "Accepted tasks", value: audit.taskCount },
                  {
                    term: "Outstanding Runs",
                    value: audit.outstandingRunCount,
                  },
                ]}
              />
              <Link
                to={`/projects/${encodeURIComponent(audit.projectId)}/audits/${encodeURIComponent(audit.auditId)}`}
              >
                Open tasks and saved results
              </Link>
            </>
          )}
        </QueryView>
      )}
    </div>
  );
}
