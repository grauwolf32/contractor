# Selected materials and hypothesis quality (Research8)

V500-021 runs on the existing demo, with `facts-ab-debug`, the configured
GLM-5.3-Flash model/sampling and global admission8. No application target or
additional demo stack is started. Workflow `eval-hypothesis-materials@2` uses
3600seconds per admitted Stage attempt; omission still means the Server's
30minute default. Physical Worker requests remain15minutes.

The seven conditions are source, source+OpenAPI, source+LikeC4, source+both,
OpenAPI-only, LikeC4-only and both-documents-only. Each alternative is compared
with a fresh source baseline, five repeats per arm: six native two-arm
experiments,60 unique Runs (source30, each alternative5). These are exploratory
paired comparisons on one toy application, not60 independent applications.

`visible/invoice_lab.py` is an exact public application snapshot. Curated OpenAPI
and LikeC4 inputs describe interfaces and intended trust boundaries, not proven
implementation controls. The12 operations were independently inventoried from
the application AST. Existing Runtime-owned Vacuum and LikeC4 validators accept
the documents with zero issues. The common material scope declares the selected
vulnerable deployment profile because the source contains both profiles. No
private cases, oracle, tests or explicit known-risk annotations reach a Worker.
Document preparation is offline and its human/agent time is outside Run costs.

Native and portable cases share one corpus containing seven exact bundles.
Seven immutable AuditProfiles select one bundle into the same Workflow's
`inputs/material`. Therefore **native source equality means common corpus
equality, not equal model-visible input**. The execution Project retains the
corpus; a generator can read only its selected Run inputs, Skill resources and
empty Project Findings. It has no Project artifact, network or workspace reader.
Actual material bytes, trusted proposal handles and task evidence are checked
for every child Run. A development canary proves the same selection path with
code in an unselected Audit input. Trace absence alone is not the isolation proof.

The stock STRIDE generator/tool composition is reused. Version1's development
probe failed before publication after invalid scope/work argument types and a
terminal Gateway argument rejection; its costs and outcomes remain separate.
Version2 adds only general tool argument and cursor guidance on a new instruction
path. A second, distinct Widget development Audit successfully published eight
hypotheses using only OpenAPI. Neither probe is a held-out Invoice Lab sample.
No further prompt tuning or favorable replacement is permitted after freezing.

`recipe.py` and `rubric.json` own the frozen assessment. Primary measures are
grounded, testable, useful unique hypotheses per Run, unsupported proof claims
and duplicates. Quality pass requires successful typed publication, at least one
useful unique item, no unsupported proof and duplicate fraction at most0.25.
An assertion in a hypothesis is not itself a claim of confirmed exploitation.
Positive control properties and conditional threats are valid; hedge keywords
are not required. The private oracle's two risk families are secondary coverage
only; other plausible properties are not false by exclusion. Empty publication
is a valid technical decision and has zero useful hypotheses.

Reviews are attributed to the Codex agent, **not authenticated human review**.
Arm labels and execution/cost outcomes are withheld during per-item review;
material modality remains visible for grounding. This is partial masking.
Review overhead is unavailable in Contractor accounting. No active check or
vulnerability verification is performed.

`prepare.py` imports a real Managed Eval dataset, freezes portable Playground
plans and registers six external-control experiments. External control is used
because this semantic agent rubric is not a registered deterministic or human
scorer. `live.py` uses existing native submission receipts, Artifact evidence,
cumulative usage and immutable external results/assessments with explicit
selections. Proposal evidence comes from real child Runs; no fabricated Audit
report or output stage is introduced. Native comparisons own their conclusions.
Cost ratios are descriptive; no token ratio promotion gate is imposed.

Freeze source/config/Skill/model/SDK/scorer/normalizer pins and commit/push before
dispatch. The consumer admits at most8 globally, reserves3032768tokens per
active member (2M total budget plus the configured1M context and32768output
overflow bound), uses75minutes per member,24hours wall and30M observed tokens.
Partial or unknown totals stop further admission; admitted work settles normally.
Failures, timeouts and unrun members remain in the fixed60 denominator. There
are no retries or summary stages in this study. All model/tool/price counters
include the whole ordinary child Run and are never summed again from phases.

Offline checks:

```sh
runtime/.venv/bin/python -m unittest discover -s tests/eval/hypothesis_materials -p 'test_*.py'
```

Live credentials, full raw outputs, exact refs and reviews remain in the private
operational directory. Safe aggregate results and explicit limitations belong
in `.local/docs/research/hypothesis-materials-evaluation.md` and task evidence.
