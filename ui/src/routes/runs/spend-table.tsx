import { dateLabel } from "../../ui/analytics-helpers";
import { SpendTokens } from "./spend-tokens";
import { groups, sortOptions } from "./spend-view";
import { useState, type ReactNode } from "react";
import type { Spend, SpendFilters } from "../../api/run-spend";
import { ContextLink } from "../../app/context-navigation";
import { formatUSD as usd } from "../../app/format";
import { Icon } from "../../app/icon";
import {
  type Analytics,
  average,
  capital,
  comparable,
  complete,
  delta,
  full,
  money,
  nf,
  pct,
  tone,
  units,
  width,
} from "./spend-format";

type Row = Spend["items"][number];
type Group = SpendFilters["group"];
type Order = SpendFilters["order"];

const labels = {
  project: "Project",
  workflow: "Workflow",
  model: "Model",
  run: "Run",
};
function filterName(query: SpendFilters, data: Spend) {
  const { value = "", facet } = query;
  switch (facet) {
    case "project":
      return value === "~standalone"
        ? "Standalone"
        : (data.projects.find((p) => p.projectId === value)?.name ??
            data.items[0]?.run?.projectName ??
            value);
    case "day":
      return dateLabel(value);
    case "coverage":
      return value === "complete"
        ? "Fully priced"
        : value === "unavailable"
          ? "Unpriced"
          : "Partial";
    case "model":
      return value === "other"
        ? "Other models"
        : value === "unattributed"
          ? "Unattributed"
          : value.slice(6);
    case "workflow":
      return value;
    default:
      return capital(value);
  }
}
function cell(label: string, content: ReactNode, cls = "") {
  return (
    <span className={"cell " + cls}>
      <span className="mobile-label">{label}</span>
      {content}
    </span>
  );
}
function GroupRow({
  row,
  group,
  max,
  data,
  drill,
}: Analytics & { row: Row; group: Exclude<Group, "run">; max: bigint }) {
  const { current: t, previous } = row;
  const model = group === "model";
  const cost = units(t.amount);
  const change = cost - units(previous.amount);
  const show = comparable(row);
  return (
    <button className="data-row grouped" onClick={() => drill(group, row.key)}>
      <span className="gname">
        <i className="ic">
          <Icon
            size={16}
            name={
              group === "model"
                ? "layers"
                : group === "project"
                  ? "projects"
                  : "workflow"
            }
          />
        </i>
        <span>
          {row.name}
          {model && <SpendTokens usage={row.usage} />}
          {!complete(t) && (
            <small className="row-status">
              {nf(full(t))} of {nf(t.count)} fully priced
            </small>
          )}
        </span>
      </span>
      {cell("Runs", nf(t.count))}
      {model ? (
        <>
          {cell("Priced calls", nf(BigInt(t.pricedCalls)))}
          {cell("Avg. per call", money(average(t, true)))}
        </>
      ) : (
        <>
          {cell("Avg. per run", money(average(t)))}
          {cell("Change", show ? delta(change) : "—", show ? tone(change) : "")}
        </>
      )}
      {cell(
        "Spend",
        <>
          {t.amount !== null && (
            <span className="gauge">
              <i style={{ width: width(cost, max) + "%" }} />
            </span>
          )}
          <b title={t.amount ?? "Unpriced"}>{usd(t.amount)}</b>
          <small>
            {t.amount === null ? "—" : pct(cost, units(data.current.amount))}
          </small>
        </>,
        "money-cell",
      )}
      <Icon name="chevron-right" size={14} />
    </button>
  );
}

function RunRow({
  row,
  query,
  expanded,
  toggle,
}: {
  row: Row;
  query: SpendFilters;
  expanded: boolean;
  toggle: () => void;
}) {
  const { run, current: t } = row;
  if (!run) return null;
  const basis =
    run.basis === "none"
      ? t.amount === null
        ? "Unavailable"
        : "No charge"
      : capital(run.basis);
  const coverage = t.partial
    ? "Partial"
    : t.unavailable
      ? "Unpriced"
      : "Complete";
  const detail = (title: string, value: ReactNode) => (
    <div>
      <dt>{title}</dt>
      <dd>{value}</dd>
    </div>
  );
  const date = new Date(run.finishedAt);
  return (
    <>
      <button
        className="data-row row-run"
        aria-expanded={expanded}
        onClick={toggle}
      >
        <span className="rname">
          <b>{run.workflow}</b>
          <small>{run.projectName}</small>
        </span>
        {cell(
          "Status",
          <span className={"tag " + run.state}>
            <i />
            {capital(run.state)}
          </span>,
        )}
        {cell("Model", run.model)}
        {cell(
          "Finished · UTC",
          <time dateTime={run.finishedAt}>
            {dateLabel(run.finishedAt)} · {date.toISOString().slice(11, 16)}
          </time>,
        )}
        {cell(
          "LLM cost",
          <>
            <b>{usd(t.amount)}</b>
            <small>{complete(t) ? basis : coverage}</small>
          </>,
          "rprice",
        )}
        <Icon name="chevron-right" size={14} />
      </button>
      {expanded && (
        <dl className="run-reader">
          {detail(
            "Run ID",
            <ContextLink
              returnLabel="Spend"
              contextState={{
                runSource: { kind: "spend", label: "Spend", options: query },
              }}
              to={"/runs/" + encodeURIComponent(row.key)}
            >
              {row.key} →
            </ContextLink>,
          )}
          {detail(
            query.facet === "model" ? "Model tokens" : "Run tokens",
            <SpendTokens
              usage={
                row.usage ??
                (query.facet !== "model" &&
                (run.inputTokens || run.outputTokens)
                  ? {
                      coverage: "partial",
                      ...(run.inputTokens !== undefined
                        ? { inputTokens: run.inputTokens }
                        : {}),
                      ...(run.outputTokens !== undefined
                        ? { outputTokens: run.outputTokens }
                        : {}),
                    }
                  : undefined)
              }
            />,
          )}
          {detail("Price source", basis)}
          {detail("Run coverage", coverage)}
          {detail("Exact cost", t.amount === null ? "—" : t.amount + " USD")}
        </dl>
      )}
    </>
  );
}
export function SpendTable({
  data,
  drill,
  query,
  change,
  loading,
  top,
}: Analytics & {
  query: SpendFilters;
  change: (group: Group, order: Order) => void;
  loading: boolean;
  top: () => void;
}) {
  const [open, setOpen] = useState<string>();
  const { group, order, facet } = query;
  const runs = group === "run";
  const model = group === "model";
  const { items, selection: t } = data;
  const max = items.reduce(
    (a, r) => (a > units(r.current.amount) ? a : units(r.current.amount)),
    0n,
  );
  const headers = runs
    ? [
        "Workflow / Project",
        "Status",
        "Model",
        "Finished · UTC",
        "LLM cost",
        "",
      ]
    : [
        labels[group],
        "Runs",
        model ? "Priced calls" : "Avg. per run",
        model ? "Avg. per call" : "Change",
        complete(data.current) ? "Spend" : "Known spend",
        "",
      ];
  const choices = sortOptions(group, comparable(data));
  const name = facet ? filterName(query, data) : "";
  return (
    <>
      <div className="tabletitle">
        <h3>Spend breakdown</h3>
        <div
          className="tabs ui-filter-chips"
          role="group"
          aria-label="Break down by"
        >
          {groups.map((g) => (
            <button
              key={g}
              aria-pressed={group === g}
              onClick={() => change(g, "spend")}
            >
              {labels[g]}s
            </button>
          ))}
        </div>
        <label className="picker">
          <Icon name="sort" size={15} />
          <select
            aria-label="Sort by"
            value={choices.some(([key]) => key === order) ? order : "spend"}
            onChange={(e) => change(group, e.target.value as Order)}
          >
            {choices.map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
          <Icon name="chevron-down" size={14} />
        </label>
      </div>
      {model && (
        <div className="selection">
          A run can use several models. Token counts include calls without a
          price. Unattributed tokens have no reliable model match.
        </div>
      )}
      {loading ? (
        <p className="no-rows" role="status">
          Loading breakdown…
        </p>
      ) : (
        <>
          {runs && (
            <div className="selection">
              {facet && (
                <button
                  className="chip"
                  onClick={() => drill()}
                  aria-label={"Clear " + name + " filter"}
                >
                  {name}
                  <Icon name="close" size={13} />
                </button>
              )}
              <strong>
                {nf(t.count)} {t.count === 1 ? "run" : "runs"}
              </strong>{" "}
              ·{" "}
              {t.amount === null
                ? "No recorded cost"
                : usd(t.amount) +
                  (facet === "model" || facet === "source"
                    ? " attributed"
                    : complete(t)
                      ? " total"
                      : " known")}
              {!complete(t) && (
                <small>
                  {nf(t.partial)} partial · {nf(t.unavailable)} unpriced
                </small>
              )}
              <button className="go" onClick={top}>
                ↑ Overview
              </button>
            </div>
          )}
          <div className={"columnhead " + (runs ? "row-run" : "grouped")}>
            {headers.map((h) => (
              <span key={h}>{h}</span>
            ))}
          </div>
          {items.map((row) =>
            group === "run" ? (
              <RunRow
                row={row}
                query={query}
                key={row.key}
                expanded={open === row.key}
                toggle={() => setOpen(open === row.key ? undefined : row.key)}
              />
            ) : (
              <GroupRow
                key={row.key}
                row={row}
                group={group}
                max={max}
                data={data}
                drill={drill}
              />
            ),
          )}
          {!items.length && (
            <div className="no-rows">
              {model
                ? "No model usage or charges recorded."
                : "No matching runs in this period."}
            </div>
          )}
        </>
      )}
    </>
  );
}
