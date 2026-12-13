# Workflow usage on 13 December 2026

**Keep the supported actions and Planner strategies.** The opportunity is shorter
new Workflow files. Removing a sole explicit default can reduce repetition, but
only when the inherited selection is identical. Existing versions stay pinned.

## Reproduce the counts

Run at repository root with the locked Runtime environment. The two Git trees
are the original review and the implementation baseline. The Go query uses the
working tree, whose configs and resolver must match the second revision for this
comparison. It passes a deliberately absent managed path to the read-only loader.

```sh
d=docs/research/2026-12-13-workflow-inventory
runtime/.venv/bin/python "$d/authored.py" c5533e123
runtime/.venv/bin/python "$d/authored.py" ca6154d70
go run "$d/effective.go"
```

Both queries produced byte-identical output on repeat. The Python reader
takes one trusted Git blob at a time, checking its size against 4 MiB before
reading. BaseLoader expands aliases and leaves `on` and scalar selectors as
strings. The counts measure authored fields, including fields supplied through
aliases. The Go reader loads the complete operator catalog once under startup
limits (4 MiB per file, 2 MiB per resolved Workflow). It prints only aggregate
counts. See [catalog limits](../../spec/platform/limits.md). No launches,
model calls, writes to a catalog or retrieval of live document bodies.

## Cohorts

Each row counts files, distinct name/version pairs, distinct names and Stages
within its own directory. Eval sources under `configs/evals/*/workflows` are
authored inputs. The scan package is separate from the operator root.

| Source | Files / versions / names | Stages | Passthrough / operation / Streamline / scan-plan / Router | Single / multi Worker | Shared | Different failed/interrupted | Escalations failed / interrupted / summarized |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| Shipped at c5533e123 | 130 / 130 / 59 | 226 | 144 / 46 / 32 / 4 / 0 | 180 / 0 | 0 | 0 | 0 / 0 / 80 |
| Shipped at ca6154d70 | 140 / 140 / 63 | 253 | 154 / 63 / 32 / 4 / 0 | 190 / 0 | 0 | 0 | 0 / 0 / 86 |
| Examples | 4 / 4 / 4 | 5 | 3 / 0 / 1 / 0 / 1 | 4 / 1 | 0 | 1 | 0 / 0 / 0 |
| E2E | 19 / 19 / 19 | 22 | 10 / 0 / 8 / 0 / 4 | 18 / 4 | 1 | 2 | 1 / 0 / 1 |
| Scan | 7 / 7 / 7 | 7 | 5 / 0 / 0 / 2 / 0 | 6 / 1 | 0 | 0 | 0 / 0 / 0 |
| Eval sources | 54 / 54 / 34 | 56 | 56 / 0 / 0 / 0 / 0 | 56 / 0 | 0 | 0 | 0 / 0 / 2 |

The first 226 Stages reconcile as 144 + 46 + 32 + 4, including 46
operations without Workers. The second tree adds document merge, rebase,
apply, Project discovery and five OpenAPI/LikeC4 successors. The net increase
is ten versions and 27 Stages (17 operations and ten passthrough). In each
cohort summarized targets are counted separately as nested Streamline calls,
never as primary strategies. All 253 shipped Stages omit session and resolve
to isolated. The only explicit session in the other cohorts is shared.

[escalating_copy](../../../configs/e2e/workflows/escalating_copy.yaml)
contributes one different pair, one failed escalation and two model overrides.
[worker_session_router](../../../configs/e2e/workflows/worker_session_router.yaml)
contributes a shared Router with two bindings and a second Streamline Stage.
[worker_summary_continuation](../../../configs/e2e/workflows/worker_summary_continuation.yaml)
contributes one summarized escalation. These are support controls.

## Selection origins

| Shipped declarations | Review | Implementation baseline |
| --- | ---: | ---: |
| Workflow Planner leaves with model, Gateway, credential and compactor | 8 | 8 |
| Workflow Worker leaves with model, Gateway and credential | 103 | 109 |
| Of those Worker leaves with explicit compactor | 3 | 7 |
| Stage Agent selections | 114 | 120 |
| Only summarizer@1 | 112 | 118 |
| Selections containing a summarizer, including mixed | 113 | 119 |
| Selections containing model, Gateway and credential | 2 | 2 |
| Inline continuation Planner leaves with all four Planner fields | 80 | 86 |

A mixed Agent leaf counts once even if four field counters increase. Of 190
resolved base Worker bindings, 119 select an explicit summarizer and 71 have
none. Seven select an explicit compactor and 183 have none. All 32 base
Planner compactor selections are explicit. The 86 continuations have 86
explicit Planner compactors and inherit 86 explicit Worker summarizers.
No active auxiliary field used the implicit catalog default in this tree.
The 118 sole declarations are candidates for author guidance, not evidence
of equivalence for all documents. The query also lists each role and field
count for every other cohort.

## Coverage and decisions

| Live cohort | Measured / population | Read boundary and missing evidence |
| --- | --- | --- |
| Managed versions | 0 / unknown | No deployment catalog selected. The managed store allows 256 versions and 64 MiB resolved in total. Discovery alone cannot count every authored override. |
| Run snapshots | 0 / unknown | No authorized snapshot sample. List selectors cannot establish historical effective settings. |
| Audit pins | 0 / unknown | No sampled baselines or child Run histories. |
| Eval pins | 0 / unknown | No sampled preparations or members. Offline manifests do not establish adoption. |

No deployment endpoint or authenticated history was provided for this
repository review. No live pages were read. Ordinary list limits are 50
default and 200 maximum, managed Eval lists 25 and 100. LIM-API-1 bounds
requests, not list responses. Before any future sample, limit each response
to 4 MiB locally and read one page at a time, projecting counts only. Stop on
an unavailable, oversized or incomplete page and keep that cohort unknown.
The script prints `null` for each of these gaps. None can support removal.

| Capability and observed use | Consumers | Decision owner and trade-off | Reopen when |
| --- | --- | --- | --- |
| Failed / interrupted escalation, 0 / 0 shipped, 1 / 0 E2E | Loader, execution overrides, Scheduler transitions, Run snapshots | Product retained both on 13 December. Separate attempt counters preserve different recovery choices. | Explicit product review after a complete managed and pinned census and a replacement for the E2E case. |
| Summarized continuation, 86 | Worker summary, Scheduler, Planner, model selection | Product retained the shared escalation mechanism on 13 December. One bounded continuation keeps current authoring. | A required continuation cannot be expressed with this one transition. |
| Shared session, 1 E2E | Session binding, Planner, Runtime Worker | Execution owners retain reuse and isolation controls despite extra lifecycle checks. | Demonstrate equivalent session behavior and account for every existing pin. |
| Router and multiple Workers, 4 Router Stages in E2E | Planner dispatch, binding validation, allocation and Runtime | Planner owners retain multi-agent support. Shipped-only counting would miss examples. | Replacement covers multi-Worker examples, execution controls and all pinned uses. |
| Alternate primary modes, 154 / 63 / 32 / 4 shipped | Resolver, Scheduler, Server operation and Runtime executors | Execution owners retain distinct routing and allocation costs. | A replacement reproduces all consuming Stages with their existing guarantees. |
| Auxiliary overrides, 120 Agent leaves | Catalog, Run, Audit and Eval resolution, deployment model choices | Configuration owners retain custom budgets. Omit an equivalent default only in future authored versions. | Paired resolver checks show drift in route, limits or continuation behavior. |
| Authoring and projections across all rows | Studio import, editing and YAML export, CLI validation, publication, OpenAPI, generated Go and TS clients, discovery and Run views | API and UI owners retain authored YAML and exact projections. Discovery is lossy. | Reconcile every public reader, authoring path and existing snapshot before any shape change. |
