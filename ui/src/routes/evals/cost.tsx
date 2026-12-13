import { useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { usePublicAPI } from "../../api/context";
import {
  getEvalCost,
  isTerminalEvalState,
  type EvalExperiment,
} from "../../api/evals";
import type { components } from "../../api/generated/public";
import { queryKeys } from "../../api/query-keys";
import { pollInterval } from "../../app/polling";
import { QueryView } from "../../app/query-view";
import { Facts, StatusChip } from "../../ui";
import { CostAmount, CostBasisLabel } from "../../widgets/llm-cost/card";
import { variantArm } from "./labels";

function Spend({ value }: { value: components["schemas"]["EvalSpend"] }) {
  return (
    <div className="eval-spend-value">
      {value.amount === null ? (
        <span>No recorded price</span>
      ) : (
        <strong>
          <CostAmount amount={value.amount} />
        </strong>
      )}
      {value.basis !== "none" && (
        <StatusChip
          size="sm"
          tone={value.basis === "reported" ? "info" : "warning"}
        >
          <CostBasisLabel basis={value.basis} />
        </StatusChip>
      )}
      {value.coverage === "partial" && (
        <StatusChip size="sm" tone="warning">
          Partial
        </StatusChip>
      )}
      {value.pending && (
        <StatusChip size="sm" tone="neutral">
          Updating
        </StatusChip>
      )}
    </div>
  );
}

export function EvalCost({ experiment }: { experiment: EvalExperiment }) {
  const api = usePublicAPI(),
    id = experiment.experimentId;
  const cache = useQueryClient();
  const terminal = isTerminalEvalState(experiment.state);
  useEffect(() => {
    if (terminal)
      void cache.invalidateQueries({
        queryKey: queryKeys.evals.cost(id),
        exact: true,
      });
  }, [cache, id, terminal]);
  const query = useQuery({
    queryKey: queryKeys.evals.cost(id),
    queryFn: ({ signal }) => getEvalCost(api, id, signal),
    staleTime: 30_000,
    refetchInterval: pollInterval<Awaited<ReturnType<typeof getEvalCost>>>({
      interval: 30_000,
      settled: (value) =>
        experiment.state === "draft" || (terminal && !value.total.pending),
    }),
  });
  return (
    <section className="eval-panel eval-spend" aria-label="Experiment LLM cost">
      <h3>LLM cost</h3>
      <QueryView
        query={query}
        loading={
          <p className="ui-caption" role="status">
            Loading cost…
          </p>
        }
        onRetry={() => void query.refetch()}
      >
        {({ total, variants }) => (
          <>
            <Spend value={total} />
            <p className="ui-caption">
              {total.executions
                ? `Known amounts for ${total.priced} of ${total.executions} executions · USD`
                : "No executions started"}
              {total.coverage === "partial" && " · Some charges are missing."}
            </p>
            {Object.keys(variants).length > 0 && (
              <dl className="eval-spend-arms">
                {Object.entries(variants)
                  .sort(([a], [b]) =>
                    (variantArm(experiment, a) ?? a).localeCompare(
                      variantArm(experiment, b) ?? b,
                    ),
                  )
                  .map(([key, v]) => {
                    const arm = variantArm(experiment, key);
                    return (
                      <div key={key}>
                        <dt>
                          {arm === "a"
                            ? "A · Baseline"
                            : arm === "b"
                              ? "B · Candidate"
                              : key}
                        </dt>
                        <dd>
                          <Spend value={v} />
                        </dd>
                      </div>
                    );
                  })}
              </dl>
            )}
            {total.amount !== null && total.executions > 0 && (
              <details>
                <summary>Exact amounts</summary>
                <Facts
                  layout="list"
                  items={[
                    { term: "Experiment", value: "USD " + total.amount },
                    ...Object.entries(variants).map(([v, s]) => ({
                      term: v,
                      value:
                        s.amount === null ? "Unavailable" : "USD " + s.amount,
                    })),
                  ]}
                />
              </details>
            )}
          </>
        )}
      </QueryView>
    </section>
  );
}
