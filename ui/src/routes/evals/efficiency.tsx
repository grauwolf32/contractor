import { duration, jumpTo } from "../../ui/analytics-helpers";
import { useQuery } from "@tanstack/react-query";
import { flushSync } from "react-dom";
import { useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { usePublicAPI } from "../../api/context";
import {
  listEvalEfficiency,
  listEvalExperiments,
  type EvalExperiment,
  type Efficiency,
  type EvalEfficiencyQuery,
} from "../../api/evals";
import { queryKeys } from "../../api/query-keys";
import { Icon } from "../../app/icon";
import { ContextLink } from "../../app/context-navigation";
import { usdUnits } from "../../app/format";
import { RefreshButton } from "../../app/refresh-button";
import { CursorControls } from "../../app/cursor-controls";
import { useURLCursorStack } from "../../app/pagination";
import { Cell, Stat } from "../../ui/analytics";
import { EvalError } from "./common";
import { experimentPath } from "./labels";
import { useEvalViewRefresh } from "./view-refresh";
import { Outcomes, Suites } from "./efficiency-charts";
import { PromptCachePanel } from "../../widgets/llm-cost/prompt-cache";
import { EfficiencySummary } from "./efficiency-metrics";
import {
  type Measure,
  type Filter,
  type Select,
  evalUSD,
  outcomes,
  priced,
} from "./efficiency-data";
const badges = {
  both: "tag outcome-both",
  gain: "tag outcome-gain",
  lost: "tag outcome-lost",
  miss: "tag",
  unresolved: "tag",
};
type Pair = Efficiency["items"][number];
function Verdict({ side }: { side: Pair["a"] }) {
  if (side.pass === null) return <span>Pending</span>;
  return (
    <span className={"result " + (side.pass ? "pass" : "fail")}>
      <Icon name={side.pass ? "check" : "close"} size={13} />
      {side.pass ? "Pass" : "Fail"}
    </span>
  );
}
function price(s: Pair["a"]) {
  return s.amount === null
    ? "—"
    : evalUSD(usdUnits(s.amount)) + (!s.priced ? "*" : "");
}
function PairRow({
  pair: r,
  open,
  toggle,
  to,
}: {
  pair: Pair;
  open: boolean;
  toggle: () => void;
  to: string;
}) {
  const arrow = <Icon name="arrow-right" size={12} />;
  return (
    <>
      <button
        className="data-row evrow"
        data-pair={r.pairId}
        aria-expanded={open}
        onClick={toggle}
      >
        <span className="rname">
          <b>{r.caseId}</b>
          <small>
            {r.suiteId} · sample {r.sample}
          </small>
        </span>
        <Cell label="A → B" style="verdicts">
          <span className="pair-values">
            <Verdict side={r.a} />
            {arrow}
            <Verdict side={r.b} />
          </span>
        </Cell>
        <Cell label="LLM cost">
          <span className="pair-values">
            {price(r.a)}
            {arrow}
            <b>{price(r.b)}</b>
          </span>
        </Cell>
        <Cell label="Duration">
          <span className="pair-values">
            {duration(r.a.durationMs)}
            {arrow}
            <b>{duration(r.b.durationMs)}</b>
          </span>
        </Cell>
        <Cell label="Outcome" style="pair-tag">
          <span className={badges[r.outcome]}>
            <i />
            {outcomes[r.outcome]}
          </span>
        </Cell>
        <Icon name="chevron-right" size={14} />
      </button>
      {open && (
        <dl className="run-reader">
          <Stat label="Pair details">
            <ContextLink returnLabel="Efficiency" to={to}>
              Open comparison →
            </ContextLink>
          </Stat>
          {(["a", "b"] as const).map((k) => (
            <Stat key={k} label={k === "a" ? "A · Baseline" : "B · Candidate"}>
              {price(r[k])} · {duration(r[k].durationMs)}{" "}
              <Verdict side={r[k]} />
            </Stat>
          ))}
          {(!r.a.priced || !r.b.priced) && (
            <Stat label="Pricing">Missing or incomplete</Stat>
          )}
        </dl>
      )}
    </>
  );
}
function ExperimentPicker({
  experiment: e,
  hub,
}: {
  experiment: EvalExperiment;
  hub: boolean;
}) {
  const api = usePublicAPI(),
    navigate = useNavigate();
  const query = { limit: 50 };
  const list = useQuery({
    queryKey: queryKeys.evals.list(query),
    queryFn: ({ signal }) => listEvalExperiments(api, query, signal),
    retry: false,
  });
  return (
    <label className="picker">
      <Icon name="layers" size={15} />
      <select
        aria-label="Experiment"
        value={e.experimentId}
        onChange={(ev) => {
          const id = ev.target.value;
          void navigate(
            id
              ? hub
                ? "/evals/efficiency?experiment=" + encodeURIComponent(id)
                : experimentPath(id, "efficiency")
              : "/evals",
          );
        }}
      >
        <option value={e.experimentId}>{e.name}</option>
        {list.data?.items
          .filter((x) => x.experimentId !== e.experimentId)
          .map((x) => (
            <option key={x.experimentId} value={x.experimentId}>
              {x.name}
            </option>
          ))}
        <option value="">All experiments…</option>
      </select>
      <Icon name="chevron-down" size={14} />
    </label>
  );
}

const filters: Record<Filter, string> = {
  all: "All",
  lost: "Regressions",
  gain: "Gains",
  unresolved: "Unresolved",
  gaps: "Gaps",
  both: "Both pass",
  miss: "Both fail",
};
export function EvalEfficiency({
  experiment: e,
  hub = false,
}: {
  experiment: EvalExperiment;
  hub?: boolean;
}) {
  const api = usePublicAPI();
  const [params, setParams] = useSearchParams();
  const id = e.experimentId,
    snapshot = params.get("viewSnapshot") ?? e.viewSnapshot;
  const refresh = useEvalViewRefresh(e, "efficiency");
  const table = useRef<HTMLElement>(null),
    overview = useRef<HTMLElement>(null),
    charts = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(""),
    [measure, setMeasure] = useState<Measure>();
  const [visible, setVisible] = useState(6);
  const jump = () => {
    setVisible(6);
    setOpen("");
    jumpTo(table.current);
  };
  const pages = useURLCursorStack({ onChange: jump });
  const filter =
      (Object.keys(filters) as Filter[]).find(
        (k) => params.get("filter") === k,
      ) ?? "all",
    suite = params.get("suiteId") ?? "";
  const query: EvalEfficiencyQuery = {
    filter,
    limit: 80,
    ...(snapshot ? { viewSnapshot: snapshot } : {}),
    ...(suite ? { suiteId: suite } : {}),
    ...(pages.cursor ? { cursor: pages.cursor } : {}),
  };
  const { data, error, isFetching, isPlaceholderData } = useQuery({
    queryKey: queryKeys.evals.efficiency(id, query),
    queryFn: ({ signal }) => listEvalEfficiency(api, id, query, signal),
    enabled: !!snapshot,
    retry: false,
    placeholderData: (prev) =>
      prev?.viewSnapshot === snapshot ? prev : undefined,
  });
  const t = data?.total;
  const metric = measure ?? (t && priced(t) && !t.unresolved ? "cost" : "pass");
  const select: Select = (f, s) => {
    const next = new URLSearchParams();
    if (hub) next.set("experiment", id);
    if (f !== "all") next.set("filter", f);
    if (s) next.set("suiteId", s);
    if (snapshot) next.set("viewSnapshot", snapshot);
    setParams(next, { preventScrollReset: true });
    jump();
  };
  function inspect(pairId: string) {
    const index = data?.items.findIndex((row) => row.pairId === pairId) ?? -1;
    if (index < 0) return;
    if (index >= visible) flushSync(() => setVisible(index + 1));
    setOpen(pairId);
    const el =
      table.current?.querySelectorAll<HTMLButtonElement>("[data-pair]")[index];
    el?.focus({ preventScroll: true });
    el?.scrollIntoView?.({ block: "center" });
  }
  return (
    <section
      id="analytics"
      className="efficiency"
      ref={overview}
      aria-label="Eval efficiency"
      aria-busy={isFetching}
      tabIndex={-1}
    >
      <div className="spend-title evaltitle">
        <div className="experiment">
          <h2>
            Experiment{" "}
            <RefreshButton
              size="sm"
              isFetching={isFetching}
              onRefresh={() => void refresh()}
            />
          </h2>
          <ExperimentPicker experiment={e} hub={hub} />
        </div>
        {t && (
          <div className="variants">
            <span className="variant">
              <i className="variant-a">A</i>
              {t.a.variantId.toLowerCase() === "baseline"
                ? "Baseline"
                : t.a.variantId + " · Baseline"}
            </span>
            <Icon name="arrow-right" size={15} />
            <span className="variant">
              <i className="variant-b">B</i>
              {t.b.variantId.toLowerCase() === "candidate"
                ? "Candidate"
                : t.b.variantId + " · Candidate"}
            </span>
          </div>
        )}
      </div>
      {!snapshot ? (
        <div className="panel blank">
          <Icon name="workflow" size={28} />
          <h3>No paired results</h3>
          <p>Results appear when the experiment has a comparison snapshot.</p>
        </div>
      ) : error ? (
        <EvalError error={error} reload={() => void refresh()} />
      ) : !data ? (
        <p role="status">Loading efficiency…</p>
      ) : (
        <>
          {(data.freshness === "stale" ||
            e.freshness === "stale" ||
            e.viewSnapshot !== data.viewSnapshot) && (
            <p role="status" className="caution">
              This comparison is out of date. Refresh to load the latest
              results.
            </p>
          )}
          <EfficiencySummary
            data={data}
            select={(k) => {
              setMeasure(k);
              jumpTo(charts.current);
            }}
            gaps={() => select("gaps")}
          />
          <div className="charts" tabIndex={-1} ref={charts}>
            <Suites {...{ data, metric, setMetric: setMeasure, select }} />
            <Outcomes {...{ data, select }} open={inspect} />
          </div>
          <PromptCachePanel
            value={data.total.a.promptCache}
            comparison={{ candidate: data.total.b.promptCache }}
          />
          <section
            className="panel breakdown"
            aria-label="Case comparison"
            ref={table}
            tabIndex={-1}
          >
            <div className="tabletitle">
              <h3>Case comparison</h3>
              <div
                role="group"
                aria-label="Outcome filter"
                className="tabs ui-filter-chips"
              >
                {(Object.keys(filters) as Filter[])
                  .filter(
                    (k) =>
                      k === filter ||
                      k === "all" ||
                      k === "lost" ||
                      k === "gain" ||
                      (k === "unresolved" && data.total.unresolved) ||
                      (k === "gaps" && data.total.gaps),
                  )
                  .map((k) => (
                    <button
                      key={k}
                      aria-pressed={filter === k}
                      onClick={() => select(k, suite)}
                    >
                      {filters[k]}
                    </button>
                  ))}
              </div>
              <label className="picker">
                <Icon name="layers" size={15} />
                <select
                  aria-label="Suite"
                  value={suite}
                  onChange={(ev) => select(filter, ev.target.value)}
                >
                  <option value="">All suites</option>
                  {data.suites.map((s) => (
                    <option key={s.suiteId} value={s.suiteId}>
                      {s.suiteId}
                    </option>
                  ))}
                </select>
                <Icon name="chevron-down" size={14} />
              </label>
            </div>
            <div className="selection">
              <span>
                {data.filteredCount} of {data.total.count} pairs
              </span>
              {(suite || filter !== "all") && (
                <button className="chip" onClick={() => select("all")}>
                  Reset <Icon name="close" size={13} />
                </button>
              )}
              <button className="go" onClick={() => jumpTo(overview.current)}>
                <Icon name="chevron-up" size={13} />
                Overview
              </button>
            </div>
            {isPlaceholderData ? (
              <p className="no-rows" role="status">
                Loading pairs…
              </p>
            ) : (
              <>
                <div className="columnhead evrow">
                  {["Case", "A → B", "LLM cost", "Duration", "Outcome", ""].map(
                    (h) => (
                      <span key={h}>{h}</span>
                    ),
                  )}
                </div>
                {data.items.slice(0, visible).map((r) => (
                  <PairRow
                    key={r.pairId}
                    pair={r}
                    open={open === r.pairId}
                    toggle={() => setOpen(open === r.pairId ? "" : r.pairId)}
                    to={
                      experimentPath(
                        id,
                        `pairs/${encodeURIComponent(r.pairId)}`,
                      ) +
                      "?viewSnapshot=" +
                      encodeURIComponent(data.viewSnapshot)
                    }
                  />
                ))}
                {!data.items.length && (
                  <p className="no-rows">No pairs match these filters.</p>
                )}
                {visible < data.items.length && (
                  <div className="more-pairs">
                    <button
                      className="chip"
                      onClick={() => setVisible((n) => n + 12)}
                    >
                      Show more <Icon name="chevron-down" size={14} />
                    </button>
                    <span>
                      {visible} of {data.items.length} on this page
                    </span>
                  </div>
                )}
                <CursorControls
                  label="Efficiency pages"
                  {...pages.controls(data.page)}
                  {...(pages.cursor ? { onFirst: pages.reset } : {})}
                />
              </>
            )}
          </section>
          <div className="method">
            {!priced(data.total) &&
              "Missing values are shown as —. * Partial price. "}
            Each comparison uses the same cases in both variants.
          </div>
        </>
      )}
    </section>
  );
}
