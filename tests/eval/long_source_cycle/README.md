# Long source-cycle comparison

The three Go catalog tests compare the methods against the current workspace
contract. In a private directory they create generator and formal/smoke profile
versions `@2` with the explicit source workspace and matching references.
The normal loader locks and resolves these versions. They exist only for the
tests and have no experiment results. All recorded outcomes below still belong
to the original `@1` studies. Run `make test-eval-history` to verify those
inputs before comparing historical results.

V547-001 tests the profile4/5 methods on two larger existing local Playground
projects, crAPI Workshop and VaultPay, with two repetitions/arm (eight original
native Audit members). The configured local Qwen and one-member/model admission
are fixed. No target runs or active requests are authorized.

The original methods do not enable compaction. Separate experimental identities
clone their instructions, templates, tools, Skills, inputs and result authority.
Both roles share compact1 with ratio0.125 (32768 tokens on the current262144
route), keepRecentGroups1, maxCompactions8 and includeReasoningfalse. The compactor
uses the same Qwen upstream with its existing8192-output auxiliary budget.
This is controlled context pressure, not a change to the model's hard context,
and not an estimate of the causal effect of compaction versus no compaction.

Both arms allow60 Tasks/60 Runs,40 hypotheses, one attempt and six hours per
Audit. The native Eval allows one member in flight, at most eight expected
members,12 hours wall time and128 million observed tokens across the series.
No per-Audit total-token quota exists; identical work ceilings do not mean
identical realized tokens. Report every member and stop, including an exhausted
series budget or an early explicit-empty decision. No selective retries or
replacement members. Qualification uses four-Task clones of each formal closure;
its costs and outcomes remain separate. At least one real committed checkpoint
and received traces are required before the formal protocol is committed and
started. Do not tune prompts by qualification semantic answers.

`fixtures.py` takes bounded, deterministic UTF-8 implementation snapshots from
an explicitly supplied `source` directory, excluding private sibling metadata,
expected answers, test code, dependency lockfiles and spoiler README files.
Per-file hashes and the selected/omitted inventory are frozen. Source comments
may still provide cues and these familiar authored projects are not a held-out
corpus. The common review contract grants no missing deployment assumptions.

Primary output is full-Audit useful unique property families per all tokens,
with strict exact-claim correctness and source-grounded reference coverage.
Controls and conditional properties are not independent vulnerabilities.
Post-hoc publication grouping remains separate from native duplicate status.
Native human-review remains unscored; assistant source adjudication is explicit.
Exact correctness covers the original statement and scope: a material narrowing
in the check's limitations does not revise its hypothesis. Source-based family
grouping is descriptive and assigned explicitly after the run. A bundled check
can cover several separately owned property families; the same family is counted
once per Audit regardless of how many hypotheses or publications mention it.
Report these groups so bundling does not itself earn or lose novelty credit.

Predeclared late work has Task ordinal greater than30; early work has ordinal
at most30. Also report generation number and selected-result count/bytes/age.
Actual compaction exposure requires a committed checkpoint before that check's
accepted conclusion or that generator's accepted proposal. Report exposure
counts and all non-exposed outcomes; do not filter the primary denominator to
successful/compacted members. Checkpoint counts, failure causes, main/compaction/
finalization tokens, repeat/contradiction behavior and exact material reads are
attributed to individual Runs. Exposed versus non-exposed is descriptive because
its selection depends on the work the model chooses.

Cross-Run accumulation uses the ordinary bounded selected observations and exact
result reads, not a shared Worker session or persistent prompt. Measure retained
IDs, newly selected versus carried history, omissions, truncation/full reads and
reuse of the same evidence. An absent older selected result is not proof of total
forgetting. An overview read does not prove comprehension. A series with no late
or checkpoint exposure cannot establish late/post-compaction quality.

Deterministic checks:

```sh
python3 -m unittest discover -s tests/eval/long_source_cycle -p 'test_*.py'
go test ./tests/eval/long_source_cycle
```

`build_catalog.py` authors the separate research manifests from the exact shipped
methods; it never edits their original identities. The catalog test resolves the
actual union and proves methods, authority and main budget policies are retained.
Private references stay outside model inputs and are not an automatic truth grader.

After all original members settle, the offline evidence path is:

```sh
python3 tests/eval/long_source_cycle/analyze.py PRIVATE_EVIDENCE PUBLIC_REPORT_DIRECTORY
python3 tests/eval/long_source_cycle/review.py PRIVATE_EVIDENCE PUBLIC_REPORT_DIRECTORY
python3 tests/eval/long_source_cycle/summarize.py PUBLIC_REPORT_DIRECTORY
python3 tests/eval/long_source_cycle/verify.py PRIVATE_EVIDENCE --output PUBLIC_REPORT_DIRECTORY
```

`review.py` only joins manually supplied source judgments to exact native IDs;
missing, duplicate or unaccepted check judgments fail. It does not infer truth
from hypothesis text, verdict words, private annotations or finding titles.
The reviewer packets omit arm labels, but the same assistant runs the study and
reviews source, so this is not independent or double-blind assessment. Incidental
Finding publications are retained as native metadata; they are outside the
assigned-check precision denominator unless explicitly reviewed separately.
Exported tool-response bytes measure delivered telemetry content, not tokens or
comprehension. Successful tool reads after a checkpoint do not by themselves
prove redundant re-reading or loss of the earlier fact.
