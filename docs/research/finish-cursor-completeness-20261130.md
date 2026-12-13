# Minimal corrections after R20

User decision, 30 November 2026: correct remaining finish, cursor and result
completeness problems with small changes, record tasks, and do not push to origin.
Tasks: V520-001, V520-002, V520-003. Baseline main:
`5cdcec53901115fac254d538ef8c8b47b3963910`.

## Findings and changes

R20's source-short Streamline failure reached `finish` after completed Worker
work, but passed a string containing an array as `artifacts`. The ordered Runtime
host classified this model argument mistake as `planner_operation_invalid`.
Strict decoding now happens inside the existing Server finish owner. Malformed
fields produce a safe `finish_rejected` tool response and one rejected-call
record; the model may correct the whole candidate within its original budgets.
Streamline and Router share this implementation. No coercion or new retry owner
was added. Unknown operations, wrong allocations and out-of-order requests retain
their previous rejection. The generated tool description states the map shape.

The reader already supports matching namespace/name assertions with a cursor;
that behavior stays. Nonmatching windows still fail before I/O. The declaration
now distinguishes a fresh explicit read, cursor continuation and continuation in
a new Worker. New study instructions remove the contradictory recommendation to
persist a cursor and later resume it. A ledger records exact revision and the
last fully completed line; a new invocation gets fresh cursors. Explicit named
reads select current, so combining them with saved evidence requires checking
revision. This study's source binding is immutable. Multi-namespace readers
still require both namespace and name for a fresh read.

R20 development published a JSON tail fragment after replacing the result
several times. `write_text_artifact` now uses the existing strict JSON decoder
before write admission for application/json and +json media types, within its
existing 1 MiB bound, off the event loop and joined on cancellation. Rejection
preserves the last accepted version and gives safe feedback; successful JSON
bytes remain unchanged. The existing finding-analysis validator retains its
stronger checks. Markdown and raw evidence storage retain their own behavior.
The tool and new instructions explicitly say every write replaces the entire
document; it never appends.

Formal R20 also had syntactically valid but incomplete or over-inclusive
results. New instructions reconcile required operations, flow IDs and receipts
against the public task/schema, including the final item, duplicates, dependencies
and out-of-scope flows. This is model guidance, not a deterministic guarantee of
semantic completeness. No private expected judgments are exposed to the Worker.
A generic schema/inventory-aware result validator would need a separate explicit
contract and caller; it is not hidden in ArtifactStore or metadata acceptance.

## Pins and delivery limits

The existing authoring path selects new unpublished Workflow/Template @6 and
protocol v8. Executed v7 protocol/lock and all earlier catalog content remain
unchanged. Both arms retain the same configured models, role output budgets,
175k context threshold, 40-member design and concurrency 12. Instructions and
feedback behavior change the treatment; a future evaluation must use new exact
source/config pins and its development/debug gate.

No live calls, demo deployment, config publication or new stand were performed
for this delivery. R20's 12/20 versus 11/20 E2E results and native inconclusive
verdict remain historical evidence, not evidence for these changes. Reopen the
coverage question after the next authorized development proof and fixed-denominator
comparison; do not infer a quality gain from deterministic tests alone.

## Verification

Final command outcomes, log digests, implementation commits and delivery status
are recorded in `tasks/evidence/v520-minimal-corrections-20261130.json`.

Final checks passed: the full shared Planner package on PostgreSQL (149 tests
including subtests, no skips), the full offline Go eval package on PostgreSQL
(5 tests, no skips), 37 Python eval tests, `make test-runtime` (7122 passed,
136 explicit skips; 627 compaction cases selected), and `make lint`.
The Runtime skips are Linux/Podman/live-provider opt-ins and are not claimed
as passed coverage. The owned disposable PostgreSQL database was dropped after
all pools stopped. No demo business data was changed.

All three implementation commits and completed tasks were merged into local main
at 7b7d426d730d6b37d10237cfa6fd356afd2bdf10. No origin push. A later metadata-only commit records this observed landing.
