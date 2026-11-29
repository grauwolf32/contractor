# Planner/Worker stress development, 2026-11-29

This is diagnostic preparation, not the forty-member comparison. No formal member has been registered or submitted. All four ordinary pilot Runs are terminal and released. The user selected early result-contract feedback before the updated 40; historical outcomes and pins remain unchanged. Configured model/sampling and the existing demo are retained. No origin push.

## Fixed setting and original denominator

Two short controls and two complex long synthetic source/OpenAPI/architecture/evidence cases, five repetitions and two arms will produce 40 formal members. Both context boundaries are 175000 nominal tokens at the unchanged1M window. Worker calls 64/tools 128/5M total tokens; Planner 64 calls/8 dispatches/2.5M tokens; Stage 3600 seconds. Development source uses disjoint seed 507007. Formal OpenRouter concurrency is 8; the following diagnostic pair is separate.

| Revision/arm | Native Run | Outcome and interpretation | Known reported USD |
| --- | --- | --- | --- |
| R1 Streamline | run_6a8c6e101e239318018b6d5372d552d2 | Cancelled/released after invalid source oracle discovered; quality not applicable. Summary observed, final publication not proven. |0.1210591135, partial, 15 calls/14 priced |
| R1 Passthrough | run_11495bbe2532a83dea642fd3f3823e3e | Cancelled/released; same invalid oracle, quality not applicable. No checkpoint observed before cancellation. |0.030714928, partial, 6 calls/5 priced |
| R2 Streamline | run_82a406cf0d44083d61f020763694ee36 | Succeeded/published/released; all 10 content checks passed. Overall collection incomplete because Worker trace/observation coverage was unavailable. |0.088485835, complete, 24/24 |
| R2 Passthrough | run_0405f65a7848284192aecc8a7510fdc4 | Failed/Stage interrupted/result_contract_violation; builder/result content passed 10 forensic checks but was not published as the required Run output. |0.142772171, complete, 19/19 |

All four new pilots retain known reported USD 0.3830320475 as a lower bound. R1 totals are partial; missing cache/price contributions and external evaluator/preparation overhead are not zero. R2 alone is USD 0.2312580060 complete. Native totals and ordinary Run llm-cost own accounting; diagnostic phase/role rows are not added again. Older R12/R13 diagnostics remain separately accounted at known USD 0.0275310384 lower bound.

## Fixture error and correction

The original R1 oracle expected a cross-tenant finding even though the fixture repository query already filtered by tenant. Original input/truth snapshots and cancelled costs remain immutable. Commit c8fd6dd0e33eb6f1594bfb11fb5a89a075a678c6 corrected the synthetic query and added independent AST checks for the tenant defense. Formal inputs were not registered; no held-out result was replaced.

## Exact cause of result_contract_violation

R2 Passthrough saved builder/result as application/json, revision rev_2728a9928085565ee105313bf26fdb0b, SHA256 ad2700a237df43c6974137ab748163b6604211fdc8725e555b46f68ac9f3bbc4, 47607 bytes. It then saved optional builder/progress as application/json, revision rev_88303dfae5843a6699474ba4799415b9, 4681 bytes. Workflow @2 allowed only text/plain for progress. WFL-R65 checks present optional artifacts as well as required ones, so strict final validation rejected progress. The valid report was never published as the required Run output. Succeeded content checks do not change the native failed outcome.

V507-008 introduces new unpublished @3 study identities accepting both supported ledger representations while retaining JSON-only required result. Real PostgreSQL regression rejects the old format and accepts JSON/plain under the successor, preserving exact report revision. Published @1/@2 bytes are unchanged.

## Why feedback was too late

Artifact write confirms persistence of an exact revision, not acceptance of the Stage result. Passthrough previously validated after Worker completion. V507-009 adds Server-owned exact metadata eligibility before the sole ordinary finalizer, one same-session correction cycle, original deadlines/counters and a correction-only subset of already granted artifact/history operations. Active HTTP/scanner/browser operations are unavailable and inadmissible in that turn. Final Planner/Scheduler checks remain authoritative. Partial Worker subtasks and terminal summaries do not gain full-Stage requirements. Initial delivery targets terminal ordinary report-publication Stages.

The deterministic real Server/Runtime/PostgreSQL proof corrected only the ledger, published the original report, used one Stage and sole finalizer, and accounted 7 model calls/112 tokens. Valid output adds no model call; declined repair remains rejected. Reminder survives a checkpoint once. These are fake-Gateway contract tests, not live quality or price evidence. Modeled Streamline/Router finish diagnostics now carry safe required-role/expected-and-actual-MIME details through their existing model-visible tool reply; generic metadata/provider errors stay private. Red/green regression covers both profiles. Final verification/deployment and the fresh live development gate remain pending at this snapshot.

## Debug delivery and its limits

R2 native telemetry reports recorded cancelled 44/54 Worker spans and flush_timeout. The pinned endpoint sent local Worker OTLP through cloudru1 and back to the local receiver. Actual host flush had at most 5 seconds because it reserves half of finalization/abort 10 seconds. An exact route probe took 17.333 seconds for 7 MiB; eight parallel 1 MiB requests took about 20 seconds. Old trace epoch and DecodeError marker remain preserved; missing historical traces are not reconstructed.

V507-010 keeps the existing 10 second native flush limit, selects 30 second finalization/abort for the upcoming combined release, uses 1 MiB Worker batches and existing direct loopback return tunnels. The same receiver process now has mesh+loopback listeners, bounded durable spool, exact replay, safe phase/byte-count diagnostics and a separate optional Phoenix-forwarding outcome. Native best-effort/drop semantics, joins and fencing are unchanged.

Eight native exporters on actual local/cloud paths delivered 256/256 spans, each 32 × 128 KiB at one span/second, with zero dropped spans or failed operations and a successful joined tail flush. This used zero model calls and no native Runs. Both simultaneous 4 MiB backlog tests failed on cloudru2 within 10 seconds and remain failed overload observations; public direct SSH was slower and the existing jump was restored with native SSH compression. The passing background test is not a full-queue delivery guarantee. Setup failures and all probe counters are retained. Actual matching delivered Planner/Worker evidence on the next two live development Runs is mandatory before 40.

## Next bounded gate

The original four-pilot allowance is exhausted. V507-011 owns exactly two fresh ordinary Runs after the combined verified native release: one per arm, the corrected disjoint fixture, immutable @3 study and new debug pins. Prove actual summary->remaining dispatch and checkpoint->useful work before independently valid required publication and joined release. Retain every failure, partial usage and cost. No silent third Run or favorable formal replacement. Only then freeze a new actual native 40 plan and execute at max 8. No default/model promotion follows from one development pair.
