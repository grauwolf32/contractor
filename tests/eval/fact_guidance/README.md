# Fact source guidance delivery probe

Four fresh inputs, each used twice under the same selected configuration.
Managed Evals requires two variants, so the two arms are explicit identical
configuration replicates, one repetition each:8members total, concurrency8.
This is a delivery/behavior probe, not a treatment comparison or general recall
estimate. Native human-review results remain unscored; attributed agent review
is recorded separately without impersonating a human evaluator.

The task-owned immutable profile reuses the existing fact_extractor_audit_eval@2
instructions and common Fact tool (V501-001), with the same configured model,
bounded32model/64tool/2Mtoken policy and Stage3600/Audit4500seconds. Repair/retry
stays off. This does not republish the completed source-guidance fix or promote
an extraction default. The normal project-facts-extract@3 entry remains available
with the updated cursor wording; its source-selection semantics are shared.

Freeze case/config/source/Runtime/model pins and verify debug delivery before
Start. Named memory and artifact-record inputs should retain their exact source;
empty/processing-only inputs can finish without a target fact. Preserve every
outcome, rejected tool call and known/unknown usage. No deliberate malformed live
call is required; deterministic suites already cover source-error correction.
