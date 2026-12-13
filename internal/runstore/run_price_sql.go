package runstore

// Both analytics views use the same Run ledger rules. The source alias is f.
const runPriceSQL = ` -- Same known-zero and missing-report distinctions as BuildLLMCostSummary.
 CASE WHEN cost->>'currency'='USD' AND cost->>'pricedCalls'<>'0' THEN (cost->>'amount')::numeric
      WHEN NOT coalesce((cost->>'historicalGap')::boolean,true) AND cost->>'reports'<>'0'
        AND cost->>'calls'='0' AND cost->>'unknownReports'='0' THEN 0
      WHEN (cost='{}'::jsonb OR (cost->>'reports'='0' AND cost->>'historicalGap'='false'))
        AND NOT EXISTS(SELECT 1 FROM stage_executions s WHERE s.run_id=f.run_id) THEN 0 END AS amount,
 cost->>'providerCalls'<>'0' AS provider, cost->>'gatewayCalls'<>'0' AS gateway`

const runCoverageSQL = ` CASE WHEN amount IS NULL THEN 'unavailable'
      WHEN cost->>'historicalGap'='true' OR cost->>'unknownReports'<>'0'
        OR cost->>'calls'<>cost->>'pricedCalls' THEN 'partial' ELSE 'complete' END AS coverage`
