# Recorded Eval regression set — 30 November 2026

This disclosed, offline corpus preserves 10 incident classes from R20, R22 and
R11. It makes representative failures reproducible and links them to the real
behavior regressions already owned by other tasks. It starts no Run, performs no
API access, and does not change the active comparison or production configuration.

The manifest bounds the set to16cases/32payload files/256KiB total and128KiB per
file. Current payload: nine files,136536bytes. Published synthetic-input outputs
are copied byte-for-byte, with hashes verified against selected artifact metadata.
Source file hashes and observation selectors retain attribution. Prompts, raw
trace envelopes, model reasoning, credentials and opaque cursor values are excluded.

| Incident | Evidence / replay | Owning implementation or next task |
| --- | --- | --- |
| `finish.artifacts` supplied as string | Recorded exact argument + existing real-PostgreSQL regression | V520-001 completed |
| Cursor arguments conflict with selected window | Recorded errors + ADK named input regression selectors | V520-002 completed |
| Cursor reused in a later invocation | Recorded expiry errors + fresh-invocation regression | V520-002 completed |
| JSON tail fragment published | Exact5346bytes, strict Runtime JSON parser and existing authoring correction test | V520-003 completed |
| OpenAPI valid but missing requested operation/dependency | Exact selected output, original input digest, existing OpenAPI/domain scorer | V524-002 pending |
| Real architecture edge outside requested scope | Exact selected output and existing long-case scorer | V524-002 pending |
| Missing negative-evidence receipts | Exact selected output and existing long-case scorer | V524-002 pending |
| Separated output limits exhaust invocation allowance | Retained six-success-between-failures observation + current ADK tests | V522-003 completed by main-chat owner; rollout postchecks active |
| Recovery feedback dropped by compaction | Recorded R22 context + deterministic request-boundary follow-up tests | V522-004 completed by main-chat owner; rollout postchecks active |
| Binary pass hides source-free usefulness regression | Attributed R11 stratum projection:14/16→12/16 while both pass4/4 | V524-004 pending |

## Run offline

From repository root, after the ordinary locked Runtime environment is ready:

```sh
export PYTHONPATH="$PWD/runtime/src"
runtime/.venv/bin/python -m unittest discover -s tests/eval/recorded_regressions -p 'test_*.py'
```

The OpenAPI test builds the existing local Go validator with dependency downloads
disabled, requires the repository Go toolchain/cache, and removes its owned binary
on completion. It fails if the validator is unavailable. Model/API network calls
are blocked. Tests use the existing `fixtures.cases`, `harness.score_api` and
`stress.score_complex`; input hashes must match the recorded originals. Changes to
these historical fixture bytes require a reviewed corpus successor, not silently
relaxing hashes or updating selected results.

The suite also checks that every linked production regression still exists.
It does **not** substitute a string-presence check for executing those tests.
For current Worker/input/JSON mechanics, run the existing owners from `runtime/`:

```sh
.venv/bin/python -m pytest tests/test_named_artifact_reads.py tests/test_text_artifact_json.py tests/test_document_response_recovery.py
```

The existing finish regression is
`internal/planner/streamline/finish_feedback_postgres_test.go`,
`TestPostgresRuntimePlannerFinishArgumentFeedback`. It requires an owned disposable
PostgreSQL database; the corpus test only verifies the mapping. A skipped database
test is not passing coverage. The main-chat owner handles full Runtime/wire/lint,
local integration and demo deployment of V522-003/004.

## Meaning and limits

Observed outputs and historical assessments remain exact. The API positive
control restores one final public route/edge; the architecture control changes
only selected edge sets to the frozen requested scope. The small valid JSON
control checks syntax only. These are **derived test controls**, not additional
model outcomes, repairs, rescored Runs or evidence of improved live quality.

The JSON parser test does not prove publication authority or cancellation; the
existing real tool tests own those guarantees. Current recovery behavior is
proved by the existing ADK tests; the recorded R22 failure itself cannot prove
that the new code was deployed. The truncated historical input trace cannot
establish feedback delivery; V522-004's deterministic request-boundary regression
supplies that distinct evidence.

R11 item counts are attributed agent judgments, not independent human truth or
confirmed vulnerabilities. Its native binary verdict stays pass. The corpus
shows why that verdict cannot establish source-free non-regression.

These historical examples are now known diagnostic fixtures. Keep them out of
future held-out quality denominators and never encode their answers, IDs, operation
names or expected dispositions into prompts or Skills. Do not mix the corrected
controls into historical cost/quality totals. No default/model promotion follows.
