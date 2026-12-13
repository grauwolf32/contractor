import { candidates, finished, type ExperimentRow } from "./comparison-group";
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, Navigate, useSearchParams } from "react-router";
import { usePublicAPI } from "../../api/context";
import { listEvalExperiments, type EvalExperiment } from "../../api/evals";
import { queryKeys } from "../../api/query-keys";
import { useDocumentTitle } from "../../app/document-title";
import { Icon } from "../../app/icon";
import { EvalError } from "./common";
import { EvalEfficiency } from "./efficiency";
import { evalListPollInterval } from "./polling";
import { useEvalExperiment } from "./queries";
import { buildBoard } from "./ranking";
import { Rankings } from "./rankings";

export function LeaderboardRoute() {
  return <Analytics />;
}
export function EfficiencyRoute() {
  return <Analytics efficiency />;
}

function Analytics({ efficiency = false }: { efficiency?: boolean }) {
  useDocumentTitle((efficiency ? "Efficiency" : "Leaderboard") + " · Evals");
  const api = usePublicAPI();
  const [params, setParams] = useSearchParams();
  const [explain, setExplain] = useState(false);
  const query = { limit: 50 };
  const list = useQuery({
    queryKey: queryKeys.evals.list(query),
    queryFn: ({ signal }) => listEvalExperiments(api, query, signal),
    refetchInterval: evalListPollInterval,
  });
  const rows = list.data?.items ?? [];
  const choices = efficiency ? rows : rows.filter(finished);
  const id = params.get("experiment") ?? "";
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
        <h1>{efficiency ? "Efficiency" : "Variant leaderboard"}</h1>
        <p>
          {list.data?.page.hasMore
            ? "No finished experiments on the latest page. Open an older experiment to inspect its results."
            : "Results appear here when an experiment finishes with a current comparison."}
        </p>
        <Link to="/evals">View experiments →</Link>
      </div>
    );
  if (efficiency) return <EvalEfficiency key={id} experiment={e} hub />;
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
          <label className="eh-select">
            <Icon name="dataset" size={15} />
            <select
              aria-label="Comparison experiment"
              value={id}
              onChange={(ev) => setParams({ experiment: ev.target.value })}
            >
              <option value={id}>{e.name}</option>
              {choices
                .filter((x) => x.experimentId !== id)
                .map((x) => (
                  <option key={x.experimentId} value={x.experimentId}>
                    {x.name} · {x.datasetId ?? x.experimentId}
                  </option>
                ))}
            </select>
          </label>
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
      {explain && (
        <div className="eh-panel eh-explain">
          <strong>One comparison group</strong>
          <p>
            The selected experiment and up to seven recent matches from the
            latest 50 are compared within one workspace, dataset revision, case
            set, repetition count, check configuration, budget and grading
            policy. Experiments without a pinned case set stand alone.
          </p>
          <p>
            Each row represents one variant in one finished experiment. Repeated
            baselines stay separate. Gains and regressions always compare B to A
            in that experiment. Unresolved pairs and stale snapshots are
            excluded.
          </p>
          <p>
            Pass rate uses every pair. Cost per pass includes failed cases.
            Missing prices and variants without passes get no cost rank. Times
            use pairs with comparable durations.
          </p>
        </div>
      )}
      {list.error && (
        <EvalError error={list.error} reload={() => void list.refetch()} />
      )}
      <Board key={id} anchor={e} rows={rows} />
    </div>
  );
}

function Board({
  anchor,
  rows,
}: {
  anchor: EvalExperiment;
  rows: ExperimentRow[];
}) {
  const api = usePublicAPI();
  const peers = candidates(anchor, rows);
  const board = useQuery({
    queryKey: queryKeys.evals.leaderboard(
      anchor.experimentId,
      anchor.viewSnapshot ?? "",
      [
        anchor.revision,
        anchor.freshness,
        anchor.state,
        anchor.deletionRequestedAt,
        peers.map((p) => [p.experimentId, p.revision, p.updatedAt]),
      ],
    ),
    queryFn: ({ signal }) => buildBoard(api, anchor, peers, signal),
    retry: false,
  });
  if (board.error)
    return (
      <EvalError error={board.error} reload={() => void board.refetch()} />
    );
  if (!board.data) return <p role="status">Comparing paired results…</p>;
  if (!board.data.rows.length)
    return (
      <section className="eh-panel eh-empty">
        <h2>No comparable results</h2>
        <p>
          Choose a finished experiment with a current snapshot and resolved
          pairs.
        </p>
        <Link
          to={
            "/evals/efficiency?experiment=" +
            encodeURIComponent(anchor.experimentId)
          }
        >
          Inspect coverage →
        </Link>
      </section>
    );
  const ds = anchor.setup?.dataset;
  return (
    <>
      {board.data.skipped > 0 && (
        <div role="status">
          {board.data.skipped} comparisons could not be loaded.{" "}
          <button className="eh-btn" onClick={() => void board.refetch()}>
            Retry
          </button>
        </div>
      )}
      <Rankings
        rows={board.data.rows}
        dataset={ds ? ds.id + " · " + ds.revision : "Single experiment"}
      />
    </>
  );
}
