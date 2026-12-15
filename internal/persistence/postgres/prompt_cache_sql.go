package postgres

// PromptCacheGapSQL applies to either a Run or its complete parent ledger.
// Money coverage tracks transport attempts and is deliberately independent.
const PromptCacheGapSQL = `(cost IS NULL OR cost->>'historicalGap'='true'
 OR coalesce(cost#>>'{promptCache,covered}','0')<>coalesce(cost->>'reports','0'))`

// PromptCacheAggregateSQL sums logical counters before any page limit.
// cache_data is a JSON counter vector and cache_gap flags incomplete inputs.
// The result is itself a vector, so overflow model buckets can be folded again.
const PromptCacheAggregateSQL = `CASE WHEN sum((cache_data->>'calls')::numeric)>0 THEN jsonb_build_object(
 'coverage',CASE WHEN bool_or(cache_gap) THEN 'partial' ELSE 'complete' END,
 'calls',sum((cache_data->>'calls')::numeric)::text,
 'hits',sum((cache_data->>'hits')::numeric)::text,
 'inputTokens',sum((cache_data->>'inputTokens')::numeric)::text,
 'cachedInputTokens',sum((cache_data->>'cachedInputTokens')::numeric)::text) END`
