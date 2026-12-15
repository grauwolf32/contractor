package evalstore

import (
	"strings"

	"github.com/grauwolf32/contractor/internal/persistence/postgres"
)

// End-to-end eligibility follows evaldomain.EndToEnd. Incomplete assessment
// is not a failure. A known execution failure is a non-pass.
// The pair projection already omits incompatible duration measurements.
const efficiencyCTE = memberCostsCTE + `,
facts AS (
 SELECT p.ordinal,p.pair_id,p.suite_id,a.case_id,a.sample,p.variant_a,p.variant_b,
 p.duration_a,p.duration_b,
 CASE WHEN p.eligibility_a='eligible' AND NOT p.conflicting_a THEN
  CASE WHEN p.execution_state_a='failed' OR p.execution_state_a='cancelled' THEN false
       WHEN p.execution_state_a='succeeded' AND p.complete_a AND p.assessment_a IN ('pass','fail')
       THEN p.assessment_a='pass' END END AS pass_a,
 CASE WHEN p.eligibility_b='eligible' AND NOT p.conflicting_b THEN
  CASE WHEN p.execution_state_b='failed' OR p.execution_state_b='cancelled' THEN false
       WHEN p.execution_state_b='succeeded' AND p.complete_b AND p.assessment_b IN ('pass','fail')
       THEN p.assessment_b='pass' END END AS pass_b,
 a.amount cost_a,b.amount cost_b,
 a.cache_data cache_data_a, b.cache_data cache_data_b,
 a.cache_gap OR coalesce(a.pending,false) AS cache_gap_a,
 b.cache_gap OR coalesce(b.pending,false) AS cache_gap_b,
 (a.amount IS NOT NULL AND NOT coalesce(a.pending,false) AND NOT coalesce(a.partial,false)
 AND p.execution_state_a IN ('succeeded','failed','cancelled')) priced_a,
 (b.amount IS NOT NULL AND NOT coalesce(b.pending,false) AND NOT coalesce(b.partial,false)
 AND p.execution_state_b IN ('succeeded','failed','cancelled')) priced_b,
 a.reported OR b.reported reported,a.estimated OR b.estimated estimated
 FROM eval_view_pairs p
 JOIN metric_source ms ON ms.experiment_id=p.experiment_id AND ms.generation=p.generation
 JOIN amounts a ON a.ordinal=p.member_ordinal_a AND a.variant_id=p.variant_a
 JOIN amounts b ON b.ordinal=p.member_ordinal_b AND b.variant_id=p.variant_b
), pairs AS MATERIALIZED (
 SELECT *, CASE WHEN pass_a IS NULL OR pass_b IS NULL THEN 'unresolved'
 WHEN pass_a AND pass_b THEN 'both' WHEN pass_a THEN 'lost'
 WHEN pass_b THEN 'gain' ELSE 'miss' END outcome,
 NOT (priced_a AND priced_b) OR duration_a IS NULL OR duration_b IS NULL AS gap
 FROM facts
)`

// Only the two fixed arm suffixes are substituted, never request values.
func armCacheSQL(arm string) string {
	return strings.NewReplacer("cache_data", "cache_data_"+arm, "cache_gap", "cache_gap_"+arm).Replace(postgres.PromptCacheAggregateSQL)
}

// Both queries use the same paired facts and aggregate expression. Only
// the single-experiment query also groups those facts by suite.
var efficiencyTotals = `
 'count',count(*),
 'priced',count(*) FILTER(WHERE priced_a AND priced_b),
 'timed',count(*) FILTER(WHERE duration_a IS NOT NULL AND duration_b IS NOT NULL),
 'reported',coalesce(bool_or(reported),false),'estimated',coalesce(bool_or(estimated),false),
 'both',count(*) FILTER(WHERE outcome='both'),'lost',count(*) FILTER(WHERE outcome='lost'),
 'gain',count(*) FILTER(WHERE outcome='gain'),'miss',count(*) FILTER(WHERE outcome='miss'),
 'unresolved',count(*) FILTER(WHERE outcome='unresolved'),'gaps',count(*) FILTER(WHERE gap),
 'a',jsonb_build_object('promptCache',` + armCacheSQL("a") + `,'variantId',min(variant_a),'passed',count(*) FILTER(WHERE pass_a),
 'amount',trim_scale(sum(cost_a))::text,'medianMs',percentile_disc(0.5) WITHIN GROUP (ORDER BY duration_a) FILTER(WHERE duration_b IS NOT NULL)),
 'b',jsonb_build_object('promptCache',` + armCacheSQL("b") + `,'variantId',min(variant_b),'passed',count(*) FILTER(WHERE pass_b),
 'amount',trim_scale(sum(cost_b))::text,'medianMs',percentile_disc(0.5) WITHIN GROUP (ORDER BY duration_b) FILTER(WHERE duration_a IS NOT NULL))) AS stats
 FROM pairs`

var efficiencySQL = `
WITH metric_source AS (SELECT $2::text AS experiment_id,$3::bigint AS generation),
` + efficiencyCTE + `,
totals AS (
 SELECT suite_id,jsonb_build_object('suiteId',coalesce(suite_id,''),` + efficiencyTotals + `
 GROUP BY GROUPING SETS ((),(suite_id))
), filtered AS (
 SELECT * FROM pairs WHERE ($4::text='' OR suite_id=$4)
 AND ($5::text IN ('','all') OR outcome=$5 OR ($5='gaps' AND gap))
), page AS (
 SELECT * FROM filtered WHERE ordinal>$6 ORDER BY ordinal LIMIT $7
)
SELECT jsonb_build_object('total',(SELECT stats FROM totals WHERE suite_id IS NULL),
 'suites',coalesce((SELECT jsonb_agg(stats ORDER BY suite_id) FROM
 (SELECT * FROM totals WHERE suite_id IS NOT NULL ORDER BY (suite_id=$4) DESC,suite_id LIMIT 100) choices),'[]'),
 'moreSuites',(SELECT count(*)>100 FROM totals WHERE suite_id IS NOT NULL),
 'filteredCount',(SELECT count(*) FROM filtered),
 'items',coalesce((SELECT jsonb_agg(jsonb_build_object('pairId',pair_id,'caseId',case_id,'sample',sample,
 'suiteId',suite_id,'outcome',outcome,'ordinal',ordinal,
 'a',jsonb_build_object('pass',pass_a,'amount',trim_scale(cost_a)::text,'priced',priced_a,'durationMs',duration_a),
 'b',jsonb_build_object('pass',pass_b,'amount',trim_scale(cost_b)::text,'priced',priced_b,'durationMs',duration_b))
 ORDER BY ordinal) FROM page),'[]'))`
