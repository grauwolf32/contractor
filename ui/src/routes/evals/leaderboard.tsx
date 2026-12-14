import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, Navigate, useSearchParams } from "react-router";
import { usePublicAPI } from "../../api/context";
import {
  listEvalExperiments,
  evalSeries,
  evalLeaderboard,
} from "../../api/evals";
import { queryKeys } from "../../api/query-keys";
import { dashboardPolling } from "../../app/dashboard-polling";
import { useDocumentTitle } from "../../app/document-title";
import { formatClock, formatTimestamp } from "../../app/format";
import { Icon } from "../../app/icon";
import { RefreshButton } from "../../app/refresh-button";
import { datasetLabel, finished } from "./comparison-group";
import { EvalError } from "./common";
import { EvalEfficiency } from "./efficiency";
import { evalListPollInterval } from "./polling";
import { useEvalExperiment } from "./queries";
import { boardRows } from "./ranking";
import { Rankings } from "./rankings";
import { SeriesPicker } from "./series-picker";

export function EfficiencyRoute() {
  useDocumentTitle("Efficiency · Evals");
  const api = usePublicAPI();
  const [params] = useSearchParams();
  const id = params.get("experiment") ?? "";
  const query = { limit: 50 };
  const list = useQuery({
    enabled: !id,
    queryKey: queryKeys.evals.list(query),
    queryFn: ({ signal }) => listEvalExperiments(api, query, signal),
    refetchInterval: evalListPollInterval,
  });
  const choices = list.data?.items ?? [];
  const anchor = useEvalExperiment(id);
  const e = anchor.data;
  const first =
    choices.find(
      (item) =>
        finished(item) &&
        item.expectedMembers > 0 &&
        (item.summary?.completeQualityPairs ?? 0) * 2 === item.expectedMembers,
    ) ??
    choices.find(finished) ??
    choices[0];
  if (!id && first)
    return (
      <Navigate
        replace
        to={{
          search:
            "?" +
            new URLSearchParams({
              ...Object.fromEntries(params),
              experiment: first.experimentId,
            }),
        }}
      />
    );
  if ((!id && list.isPending) || (id && anchor.isPending))
    return <p role="status">Loading experiments…</p>;
  if (anchor.error || (!id && list.error))
    return (
      <EvalError
        error={anchor.error ?? list.error}
        reload={() => void (id ? anchor.refetch() : list.refetch())}
      />
    );
  if (!e)
    return (
      <div className="eh-empty">
        <h1>Efficiency</h1>
        <p>
          {list.data?.page.hasMore
            ? "No finished experiments on the latest page. Open an older experiment to inspect its results."
            : "Results appear here when an experiment finishes with a current comparison."}
        </p>
        <Link to="/evals">View experiments →</Link>
      </div>
    );
  return <EvalEfficiency key={id} experiment={e} hub />;
}

export function LeaderboardRoute() {
  useDocumentTitle("Leaderboard · Evals");
  const api = usePublicAPI();
  const [params, setParams] = useSearchParams();
  const [explain, setExplain] = useState(false);
  const id = params.get("experiment") ?? "";
  const series = useQuery({
    queryKey: queryKeys.evals.series,
    queryFn: ({ signal }) => evalSeries(api, signal),
    ...dashboardPolling(undefined),
  });
  const board = useQuery({
    queryKey: queryKeys.evals.leaderboard(id),
    enabled: !!id,
    queryFn: ({ signal }) => evalLeaderboard(api, id, signal),
    ...dashboardPolling(undefined),
  });
  const groups = series.data ?? [];
  const first = groups[0];
  if (!id && first) {
    const next = new URLSearchParams(params);
    next.set("experiment", first.experimentId);
    return <Navigate replace to={{ search: "?" + next.toString() }} />;
  }
  const entries = board.data ?? [];
  const active = groups.find((g) => g.seriesId === entries[0]?.seriesId);
  const rows = boardRows(entries, id);
  const excluded = entries.length - rows.length / 2;
  const selected = entries.find((e) => e.experimentId === id);
  const last = id ? board.dataUpdatedAt : series.dataUpdatedAt;
  const refresh = () => {
    void series.refetch();
    if (id) void board.refetch();
  };
  const loading = (!id && series.isPending) || (!!id && board.isPending);
  const error = series.error ?? board.error;
  return (
    <div className="eh-stack">
      <div className="eh-row">
        <h1>
          <span className="eh-mark" data-tone="3">
            <Icon name="trophy" size={18} />
          </span>
          Variant leaderboard
        </h1>
        <div className="eh-tools">
          {!!last && (
            <small title={formatTimestamp(new Date(last).toISOString())}>
              {error ? "Last loaded" : "Updated"} {formatClock(new Date(last))}
            </small>
          )}
          <RefreshButton
            size="sm"
            isFetching={series.isFetching || board.isFetching}
            onRefresh={refresh}
          />
          <button
            className="eh-btn"
            aria-expanded={explain}
            onClick={() => setExplain(!explain)}
          >
            <Icon name="info" size={14} />
            How we rank
          </button>
        </div>
      </div>
      {groups.length > 0 && (
        <SeriesPicker
          groups={groups}
          active={active}
          count={entries.length}
          onChoose={(value) => {
            const next = new URLSearchParams(params);
            next.set("experiment", value);
            next.delete("variant");
            next.delete("viewSnapshot");
            next.delete("filter");
            setParams(next);
          }}
        />
      )}
      {explain && (
        <div className="eh-panel eh-explain">
          <strong>One series, the same comparison rules</strong>
          <p>
            Experiments share a workspace, execution mode and kind, dataset
            revision, cases, repetitions, checks, budget and grading policy.
            Unpinned experiments stand alone.
          </p>
          <p>
            Each finished experiment contributes its own baseline A and
            candidate B. Only current results with all pairs resolved enter the
            ranking. Gains and regressions compare B with its own A.
          </p>
          <p>
            Pass rate uses every pair. Cost per pass includes failed cases.
            Missing prices and variants without passes get no cost rank. Times
            use pairs with comparable durations.
          </p>
        </div>
      )}
      {error && <EvalError error={error} reload={refresh} />}
      {loading && <p role="status">Loading comparison series…</p>}
      {excluded > 0 && (
        <p role="status" className="eh-exclusion">
          {excluded}{" "}
          {excluded === 1 ? "experiment excluded" : "experiments excluded"} with
          unresolved pairs.
          {selected?.total.unresolved
            ? " This includes the linked experiment."
            : ""}
        </p>
      )}
      {rows.length > 0 ? (
        <Rankings
          key={id}
          rows={rows}
          dataset={
            active?.dataset
              ? datasetLabel(active.dataset)
              : entries.length === 1 && active
                ? "Single experiment"
                : "per experiment"
          }
        />
      ) : (
        !error &&
        !loading && (
          <section className="eh-panel eh-empty">
            <h2>No comparable results</h2>
            <p>
              {id
                ? "Choose a finished series with current results and resolved pairs."
                : "Series appear when finished experiments have current results."}
            </p>
            <Link
              to={
                id
                  ? "/evals/efficiency?experiment=" + encodeURIComponent(id)
                  : "/evals"
              }
            >
              {id ? "Inspect coverage →" : "View experiments →"}
            </Link>
          </section>
        )
      )}
    </div>
  );
}
