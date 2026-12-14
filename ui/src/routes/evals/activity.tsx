import { useQuery } from "@tanstack/react-query";
import { useExperimentChoices } from "./queries";
import { useId, useState } from "react";
import { Link, useSearchParams } from "react-router";
import {
  getProjectFindingSource,
  listOwnerAudits,
  listOwnerFindings,
} from "../../api/audits";
import type { PublicAPI } from "../../api/client";
import { usePublicAPI } from "../../api/context";
import { stringRule } from "../../api/contract";
import type { components } from "../../api/generated/public";
import { invalidAPIResponse } from "../../api/error";
import { listProjects } from "../../api/projects";
import { queryKeys } from "../../api/query-keys";
import { listRuns } from "../../api/runs";
import { ContextLink } from "../../app/context-navigation";
import { useDocumentTitle } from "../../app/document-title";
import { QueryView } from "../../app/query-view";
import { RecordedTime } from "../../app/recorded-time";
import {
  findingStateLabel,
  checkStateLabel,
  runStateLabel,
  type VocabularyLabel,
} from "../../app/vocabulary";
import { auditProfileLabel } from "../../modules/checks/labels";
import { Button, EmptyState, Field, StatusChip } from "../../ui";
import { DecisionMarkdown } from "../decisions/markdown";
import { SourceEvidence } from "../issues/evidence-panel";
import { issuePath } from "../issues/links";
import { EvalFrame } from "./common";
import "./activity.css";

const sections = {
  findings: "Findings",
  projects: "Projects",
  runs: "Runs",
  checks: "Checks",
};
type Section = keyof typeof sections;
const evaluationFilter = stringRule("EvaluationFilter");
const dimensions = [
  ["evalId", "Experiment ID"],
  ["variant", "Variant"],
  ["caseId", "Case"],
  ["sample", "Sample"],
] as const;
type Observation = components["schemas"]["FindingEvaluation"];
interface Activity {
  id: string;
  title: string;
  href: string;
  time: string;
  status: VocabularyLabel;
  context: string;
  source?: Observation;
}

async function readPage(
  api: PublicAPI,
  section: Section,
  params: URLSearchParams,
  signal: AbortSignal,
): Promise<{ items: Activity[]; page: components["schemas"]["PageInfo"] }> {
  const cursor = params.get("cursor");
  const request = { scope: "eval" as const, ...(cursor ? { cursor } : {}) };
  switch (section) {
    case "findings": {
      const filters: Partial<Record<(typeof dimensions)[number][0], string>> =
        {};
      for (const [key] of dimensions) {
        const value = params.get(key);
        if (value) filters[key] = value;
      }
      const result = await listOwnerFindings(
        api,
        {
          ...request,
          ...filters,
          ...(params.get("managedOnly") === "true"
            ? { managedOnly: true }
            : {}),
        },
        signal,
      );
      return {
        page: result.page,
        items: result.items.map((row) => {
          const source = row.evaluation;
          if (!source)
            throw invalidAPIResponse(200, "Missing evaluation observation");
          return {
            id: source.receiptId,
            title: row.title + (row.titleTruncated ? "…" : ""),
            context: row.projectId,
            href: issuePath(row.projectId, row.findingId),
            time: source.observedAt,
            status: findingStateLabel(row.state),
            source,
          };
        }),
      };
    }
    case "projects": {
      const result = await listProjects(
        api,
        { ...request, kind: "project" },
        signal,
      );
      return {
        page: result.page,
        items: result.items.map((row) => ({
          id: row.projectId,
          title: row.name,
          context: row.projectId,
          href: "/projects/" + encodeURIComponent(row.projectId),
          time: row.createdAt,
          status:
            row.lifecycle === "active"
              ? { label: "Active", tone: "idle" }
              : { label: "Deleting", tone: "idle" },
        })),
      };
    }
    case "runs": {
      const result = await listRuns(api, request, signal);
      return {
        page: result.page,
        items: result.items.map((row) => ({
          id: row.runId,
          title: row.workflow,
          context: [
            row.labels["eval.id"],
            row.labels["eval.leg"],
            row.labels["eval.case"],
            row.runId,
          ]
            .filter(Boolean)
            .join(" · "),
          href: "/runs/" + encodeURIComponent(row.runId),
          time: row.createdAt,
          status: runStateLabel(row.state),
        })),
      };
    }
    case "checks": {
      const result = await listOwnerAudits(api, request, signal);
      return {
        page: result.page,
        items: result.items.map((row) => ({
          id: row.auditId,
          title: auditProfileLabel(row),
          context: row.projectId + " · " + row.auditId,
          href:
            "/projects/" +
            encodeURIComponent(row.projectId) +
            "/audits/" +
            encodeURIComponent(row.auditId),
          time: row.createdAt,
          status: checkStateLabel(row.state),
        })),
      };
    }
  }
}

function ObservationDetail({
  projectId,
  receiptId,
}: {
  projectId: string;
  receiptId: string;
}) {
  const api = usePublicAPI();
  const query = useQuery({
    queryKey: ["project-findings", projectId, "sources", receiptId],
    queryFn: ({ signal }) =>
      getProjectFindingSource(api, projectId, receiptId, signal),
    retry: false,
  });
  return (
    <QueryView
      query={query}
      errorContext="The observation could not be loaded."
    >
      {(source) => (
        <div className="eval-observation">
          <h3>{source.document.title}</h3>
          <DecisionMarkdown source={source.document.description} />
          <p className="ui-caption">
            {source.origin.runDeleted ? (
              "Run deleted"
            ) : (
              <ContextLink
                returnLabel="Evaluation findings"
                to={"/runs/" + encodeURIComponent(source.origin.runId)}
              >
                Open Run
              </ContextLink>
            )}{" "}
            · {source.origin.runId}
          </p>
          <SourceEvidence source={source} />
        </div>
      )}
    </QueryView>
  );
}

function Filters() {
  const [params, setParams] = useSearchParams();
  const suggestions = useId();
  const [browse, setBrowse] = useState(false);
  const choices = useExperimentChoices(browse);
  return (
    <form
      className="eval-observation-filters"
      key={params.toString()}
      onSubmit={(event) => {
        event.preventDefault();
        const form = new FormData(event.currentTarget);
        const next = new URLSearchParams();
        for (const [key] of dimensions) {
          const value = form.get(key);
          if (typeof value === "string" && value) next.set(key, value);
        }
        if (form.has("managedOnly")) next.set("managedOnly", "true");
        setParams(next);
      }}
    >
      {dimensions.map(([key, label]) => (
        <Field key={key} label={label}>
          {(control) => (
            <input
              {...control}
              name={key}
              list={key === "evalId" ? suggestions : undefined}
              onFocus={() => {
                if (key === "evalId") setBrowse(true);
              }}
              placeholder={key === "evalId" ? "Choose or paste an ID" : "All"}
              defaultValue={params.get(key) ?? ""}
              maxLength={evaluationFilter.maxLength}
              onChange={({ currentTarget }) => {
                currentTarget.setCustomValidity(
                  !currentTarget.value ||
                    evaluationFilter.test(currentTarget.value)
                    ? ""
                    : "Use at most " +
                        evaluationFilter.maxBytes +
                        " UTF-8 bytes.",
                );
              }}
            />
          )}
        </Field>
      ))}
      <datalist id={suggestions}>
        {choices.data?.map((item) => (
          <option key={item.experimentId} value={item.experimentId}>
            {item.name}
          </option>
        ))}
      </datalist>
      {choices.isError && (
        <p role="status">
          Could not load suggestions. Enter the experiment ID or{" "}
          <Button size="xs" onClick={() => void choices.refetch()}>
            Retry
          </Button>
        </p>
      )}
      <div className="ui-toolbar">
        <label>
          <input
            type="checkbox"
            name="managedOnly"
            defaultChecked={params.get("managedOnly") === "true"}
          />{" "}
          Managed only
        </label>
        <Button type="submit" size="sm" variant="primary">
          Apply
        </Button>
        <Link to="/evals/findings">Clear</Link>
      </div>
    </form>
  );
}

export function EvalActivityRoute({ section }: { section: Section }) {
  const api = usePublicAPI();
  const [params, setParams] = useSearchParams();
  const [expanded, setExpanded] = useState<string>();
  const title = sections[section];
  useDocumentTitle("Evaluation " + title.toLowerCase());
  const result = useQuery({
    queryKey: queryKeys.evals.activity(section, params.toString()),
    queryFn: ({ signal }) => readPage(api, section, params, signal),
    retry: false,
  });
  function page(cursor?: string) {
    const next = new URLSearchParams(params);
    if (cursor) next.set("cursor", cursor);
    else next.delete("cursor");
    setParams(next);
  }
  return (
    <EvalFrame
      title={title}
      breadcrumb={[{ label: "Evals", to: "/evals" }, { label: title }]}
      description={
        section === "findings"
          ? "Each row is one observation. Open its title to review the shared issue."
          : undefined
      }
      action={
        <Button
          size="sm"
          disabled={result.isFetching}
          onClick={() => void result.refetch()}
        >
          Refresh
        </Button>
      }
      tabs={
        <div className="eval-tabs-row">
          <nav
            className="eval-tabs eval-activity-tabs"
            aria-label="Evaluation activity"
          >
            {Object.entries(sections).map(([key, label]) => (
              <Link
                key={key}
                to={"/evals/" + key}
                aria-current={section === key ? "page" : undefined}
              >
                {label}
              </Link>
            ))}
          </nav>
        </div>
      }
    >
      {section === "findings" && <Filters />}
      <QueryView
        query={result}
        errorContext={
          "Evaluation " + title.toLowerCase() + " could not be loaded."
        }
      >
        {(data) => (
          <>
            {data.items.length === 0 ? (
              <EmptyState
                title={
                  data.page.hasMore || params.has("cursor")
                    ? "No matches on this page"
                    : "No matching " + title.toLowerCase()
                }
              >
                {data.page.hasMore
                  ? "Continue to the next page to see more results."
                  : undefined}
              </EmptyState>
            ) : (
              <ul className="eval-activity" role="list">
                {data.items.map((row) => (
                  <li key={row.id}>
                    <div className="eval-activity-heading">
                      <ContextLink
                        returnLabel={"Evaluation " + title.toLowerCase()}
                        to={row.href}
                      >
                        {row.title}
                      </ContextLink>
                      <StatusChip tone={row.status.tone} size="sm">
                        {row.status.label}
                      </StatusChip>
                      <RecordedTime value={row.time} className="ui-caption" />
                    </div>
                    {row.source ? (
                      <>
                        <dl className="eval-observation-facts">
                          {dimensions.map(([key, label]) => (
                            <div key={key}>
                              <dt>{label}</dt>
                              <dd>{row.source?.[key] || "—"}</dd>
                            </div>
                          ))}
                        </dl>
                        <div className="ui-toolbar">
                          <Button
                            size="xs"
                            aria-expanded={expanded === row.id}
                            onClick={() =>
                              setExpanded(
                                expanded === row.id ? undefined : row.id,
                              )
                            }
                          >
                            {expanded === row.id
                              ? "Hide observation"
                              : "View observation"}
                          </Button>
                          <span className="ui-caption">
                            {row.source.managed ? "Managed" : "Labelled"} ·{" "}
                            {row.context}
                          </span>
                        </div>
                        {expanded === row.id && (
                          <ObservationDetail
                            projectId={row.context}
                            receiptId={row.id}
                          />
                        )}
                      </>
                    ) : (
                      <span className="ui-caption">{row.context}</span>
                    )}
                  </li>
                ))}
              </ul>
            )}
            {(params.has("cursor") || data.page.hasMore) && (
              <nav
                className="eval-pages"
                aria-label="Evaluation activity pages"
              >
                <Button
                  size="xs"
                  disabled={!params.has("cursor")}
                  onClick={() => page()}
                >
                  First page
                </Button>
                <Button
                  size="xs"
                  disabled={!data.page.nextCursor}
                  onClick={() => page(data.page.nextCursor)}
                >
                  Next page
                </Button>
              </nav>
            )}
          </>
        )}
      </QueryView>
    </EvalFrame>
  );
}
