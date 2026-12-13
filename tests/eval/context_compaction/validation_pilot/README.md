# Source-backed validation pilot (V500-014)

**Archived experiment.** The original builder selected a tool that has since
been retired. The protocol below describes the recorded run. Keep its catalog
out of current deployments. From the repository root, `make test-eval-history`
checks the frozen bytes. The scorer remains in the offline compaction suite.

This is a separate ten-member functional experiment, not a rerun of R6. It
analyzes a ZIP with three explicit FastAPI operations; it does not install,
start or deploy the source application. Both arms use the same source/report
bytes, model policy, builder instruction, no-summary/full-context builder and
`maxAttempts: 2` for builder failures/interruption. The treatment adds the
existing OpenAPI validator/minimal-repair Stage, its required report, bounded
retry and real summary continuation. All additional work counts in native usage.

The `validation-pilot-none@1` and `validation-pilot-repair@1` Workflows and their
template and instruction identities belonged to this experiment. Its original
setup extended the operator catalog and lock on the existing demo stand.
The ordinary shipped dependency definitions and instructions remain exact
versioned references and must be included in the freeze closure.

Before dispatch, freeze one external Managed Eval with five samples per arm,
seed500014, concurrency4, debug `facts-ab-debug`, the source ZIP/report digests,
all effective policies/model aliases/configuration bodies, actual Runtime source
and lock attestation, normalizer5, scorer and independent validator source/binary
pins. Native `source`/`tasks` pins must be verified. Preparation creates/uploads
only task-owned records and never submits members. The operator must retain and
review/push the safe freeze evidence before starting the ten fixed members.

`validation_pilot.py` reuses the production strict YAML/OpenAPI parser and
provenance rules, the existing Go kin-openapi validator, and the production
bounded Vacuum runner. It independently checks final artifact structure, exact
source routes/statuses, absence of invented security and implementation-file
provenance. These bounded checks do not establish complete semantic equivalence
of every response model or framework behavior. Actual `validate_openapi` tool
returns are read separately from original OTLP and matched to the final output
by exact artifact bytes; a Markdown claim is not validator evidence. Absence of
that activation is separate from artifact validity. Unknown independent
validator availability is incomplete coverage, not a valid or invalid document.

Retain all ten outcomes and native selected result/assessment hashes. Native
comparison owns conclusions, denominators, exclusions and cost/token pairs;
do not compute a competing verdict. Report whether validation, changed domain
mutations, retry or summarized continuation actually activated. Five samples of
one synthetic source fixture cannot select defaults, establish general quality
improvement or claim identical provider checkpoints. A valid builder-only
baseline is a useful no-improvement outcome.

The private operator scripts and receipts for this campaign live under
`.local/eval-validation-demo-20261128`, separate from immutable repository
fixtures. They reuse the existing public Eval helpers, preserve four active
members at most, stop new admission on incomplete usage, and cancel/join owned
in-flight work after an outer deadline. They preserve demo business data and all
R6 identities. New source or scorer content requires a new immutable experiment.
