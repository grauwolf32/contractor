# Output-budget comparison on the existing demo — 30 November 2026

All **40/40** frozen members executed, were scored and explicitly selected. The native experiment is **finished/current**, with no unsubmitted member or unverified source/task pin. All Runs are released; all four existing Runtime owners are idle with16 free slots and no pending release. Debug coverage is40/40. Native conclusion: **inconclusive**.

This study implements the user's requested output-token floor: Planner16,384→24,576 and summarizer8,192→24,576; Worker/finalizer32,768 and compactor56,000 remain higher. Model aliases, sampling/reasoning,175k context thresholds, cumulative budgets, instructions, tools and3600-second Stage allowance remain fixed. New Workflows/Templates@5 and protocol/scorer@7 were published on the same demo. The old interrupted R19 remains unchanged.

## Fixed denominator and full cost

| Measure | Streamline + summary | Passthrough + compaction |
| --- | ---: | ---: |
| Expected / executed / selected |20 /20 /20|20 /20 /20|
| Successful execution and published output |19/20|18/20|
| End-to-end quality pass |12/20|11/20|
| Total tokens, complete |44,755,878|21,822,173|
| Model calls, all priced |676|247|
| Native full tool calls / failures |738 /161|305 /11|
| Reported USD, complete |3.3814110336|1.9020275413|
| Whole-arm USD per passing result |0.2817842528|0.1729115947|
| Debug complete |20/20|20/20|
| Long-case activation with useful continuation |10/10|9/10|

Formal total: **66,578,051 tokens;923 priced model calls;USD5.2834385749**. The two disjoint development Runs cost another **USD0.6195064779** (88 calls); combined measured spend is **USD5.9029450528**. Native member.usage and Run llm-cost own totals; Planner, finalization, summary, compactor and repeated/recovery work are included. Phase/model views are not additional totals. Cached-input counters and external evaluator resource cost are unavailable, never assumed zero. The evaluator made no model calls.

Streamline costs about1.78× as much in this matrix, with one more end-to-end pass. This is not evidence of a quality winner. Paired outcomes:7 both pass,5 Streamline only,4 Passthrough only,4 neither. The descriptive fixed-fixture stratified bootstrap interval for Passthrough minus Streamline is **−35 to+25 percentage points** around−5pp. Native quality comparison has17 complete pairs, with3 `quality-incomplete` exclusions from failed execution; all20 token/cost pairs are complete. The full20-per-arm denominator above retains those failures.

| Case | Streamline E2E | Passthrough E2E |
| --- | ---: | ---: |
| source-short |4/5|5/5|
| api-control |4/5|3/5|
| cross-evidence-long |2/5|2/5|
| versioned-evidence-long |2/5|1/5|

## What the traces and exact artifacts establish

- Streamline completed all10 long Runs and published their outputs. All24 formal summarizer calls succeeded; every long case showed trusted summary, later dispatch and useful continuation. The former inability to demonstrate ordinary summary continuation is resolved for this run. Comparison with interrupted R19 does not isolate a causal budget effect.
- Passthrough showed useful post-checkpoint activity in9/10 long Runs. Its two execution failures were `worker_output_limit_exceeded` at32,768 tokens and `worker_compaction_failed (output_limit_exceeded)` with the configured compactor policy56,000. Higher limits alone do not guarantee bounded useful output. Activation and publication remain separate: one failed Run had already crossed a checkpoint.
- One short Streamline Run failed `planner_operation_invalid` after the Worker produced its artifacts. The Planner called `finish` with `artifacts` as a string containing an array. The contract requires a map of output name to namespace/name. Strict decoding fails before ordinary candidate feedback; this is a model-argument feedback gap, not evidence of missing Worker work. Exact projected arguments are retained without model reasoning text.
- Native full tool-failure counters are161 versus11. The Worker tool records specifically contain151 versus8 failed `read_artifact` calls. Streamline diagnostics include81 conflicting max_lines,33 conflicting start_line,18 expired/invocation-owned cursors,18 missing namespace/name, and one missing artifact. These are overlapping views of the same work. One long Run also exhausted a Worker token budget during repeated work but later published through the Planner's existing continuation.
- Eight long outputs fail the exact architecture selection. Six fail only that check. The extra `caller -> gateway` edge really exists in the supplied LikeC4; the public task requests only the two service edges. This is contract/selection precision and must not be described as an invented architecture or an incorrect security hypothesis. Original scores remain unchanged.
- All37 published formal outputs are syntactically valid JSON. Three API-control outputs are valid OpenAPI but omit the same final operation and its dependency. One omission consequently triggers several checks; these are not four independent defects per output. Additional long-case failures include missing coverage, source provenance, negative receipts and uncertainty scope; exact per-member checks and differences are retained.
- The separate development Streamline Run succeeded operationally after two summaries but published a JSON tail fragment. Five calls replaced builder/result; the final5,346 bytes exactly match the model's write_text_artifact argument. Server did not trim a complete document. The current authoring tool requests complete text and checks version/size, but application/json is not a syntax validation guarantee. This development failure was retained; no favorable replacement was sampled. The other development Run passed with two checkpoints. Neither outcome is added to the formal denominator.

## Minimal follow-up proposals, not implemented in this study

1. Feed malformed model `finish` arguments back through the existing bounded finish path, while keeping strict types and authority/order failures. Do not silently coerce a string/array to a map.
2. Simplify continuation guidance around fresh-read arguments, exact cursor continuation, revision and nextStartLine. Keep invocation-owned cursors out of portable continuation instructions. Preserve the current meaningful conflict checks.
3. Check the full operation/flow/receipt inventory and public schema before final publication through existing result/domain validators. Structural OpenAPI validity alone misses coverage. Use general methodology, not benchmark-specific names or dispositions.
4. Consider bounded JSON syntax feedback at the existing model-authoring/result boundary and explicit whole-replacement wording. Preserve generic Artifact storage for raw external observations. This requires a separate scoped task and sibling-path review before code.

## Protocol, limitations and delivery

Existing demo only; source6ff1baf1c878456871ae45f53a1452510796a598, same configured GLM role aliases, debug, concurrency12,16 Runtime slots. Streamline may hold a Planner and a Worker slot; scheduling and queue overhead belong to this composition comparison. Wall time is not isolated inference time. Four synthetic fixtures with five paired repeats do not establish behavior across real projects. There is no context-management-none baseline and no model/default promotion.

The exact freeze was committed locally as a8020e0f4 before first formal dispatch. The first preparation GET encountered409 while native members materialized; the same retained registration keys were resumed, without another experiment or duplicate dispatch. The formal consumer completed in one invocation. No migrations, extra stand, origin push or in-flight policy changes occurred. Previous R6/R7/research/R19 outcomes and immutable identities remain exact.

The policy and preparation work is in local main. Final result integration and the requested HTML report are recorded in `tasks/evidence/v519-002-report-delivery-20261130.json` and the operator CONTINUE file. No remote push is authorized.

Verification: full Go comparison package,37 offline Python regressions and make lint passed. Exact output downloads were hash-checked against all37 selected published artifacts. The final report retains native exclusions and all40 selections. Heavy-I/O or unrelated full release gates are not claimed.

Evidence: [summary](summary.json), [all40 members](members.json), [native report](native-report.json), [native pairs](native-pairs.json), [freeze](safe-freeze.json), [observations](observations.json).
