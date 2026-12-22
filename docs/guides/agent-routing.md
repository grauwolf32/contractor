# Choose where control returns

Use the smallest route that gives the reader its inputs, a way to use
them and a place to return the result. Inspect the resolved template's
[tool grants](agent-role-tools.md) as well as the Workflow.

| Work | Who continues | Required handoff |
| --- | --- | --- |
| Read an assigned row | The same Worker receives the tool observation | Grant artifact reading and pass the pinned input alias. |
| Preserve the entire note | Scheduler advances after `artifact-copy@1` | Bind exactly one `source` to one `copied` result. |
| Choose a prepared Worker for a follow-up | Router receives the subtask result and must finish the same Stage | Use the logical name and subtask ID. The Planner can only choose prepared roles. |
| Choose a different continuation | The selecting Worker stops. Scheduler starts the pinned branch and joins the accepted output. | Declare a closed action table, source mapping, visible parameters, bounded open fields and result slot. |

## Trace one choice

The [selector](../../tests/e2e/testdata/agent-routing/choice.yaml) has
`catalog` and a private decoy. `catalog` names the Run fork of `source`.
For a summary the reader receives `notes` through that mapping and the
short task as a string. For a copy the pinned Workflow receives `note`.
Neither mapping carries a transcript. Only the selector gets the private
input and goal. The child needs its own grant to call `read_input`.

First check admission. A missing required source prevents a runnable
assignment. Next check the prepared menu. The negative `unreadable`
branch has the right input and an objective mentioning `read_input`,
but its template can only write. The fixture verifies the missing grant
and injects a child failure. Contractor does not infer a permission from
prose or automatically diagnose an impossible objective.

For a valid choice distinguish the saved decision, accepted Stage, child
result, common join and final Run output. Unknown actions and mixed
read/action replies cannot dispatch a child. A 161-character open field
against a 160-character bound receives a narrow correction. The accepted
task is delivered once. Never rerun the selector after an ambiguous reply.
The [PostgreSQL recovery test](../../internal/scheduler/action_context_postgres_test.go)
loses the acknowledgement on either side of the transition and changes
the decision head. Recovery uses the accepted revision and rejects a
substitute task. The [process test](../../tests/e2e/agent_routing_contracts_test.go)
also redelivers the keyed request and compares the child and revision.

## Compare the same nine-byte timetable

| Path | Scripted model turns | Model tool calls | Repeated source bytes in read results | Observed Stages |
| --- | ---: | ---: | ---: | --- |
| Direct copy | 0 | 0 | 0 | One Server operation |
| Selected copy | 1 | 1 | 0 | Selector, copy, join, publication |
| Selected summary with argument correction | 7 | 3 | 9 | Selector, reader, join, publication |
| [Router](../../tests/e2e/testdata/agent-routing/router.yaml) | 6 | 5 | 0 | One Stage with a Planner and a reader subtask |

Count tool calls in model responses. A structured completion and its
correction are turns. Server-side copies and internal receipts are separate.
Repeated source bytes exclude transport encoding and replayed chat history.
The process test counts allocation records and waits for release. A direct
copy uses zero slots. The selected copy has one selector allocation. The
summary uses two successive Worker allocations. No parent Worker needs
to retain a slot while Scheduler runs the branch. Router reserves three
slots together for the Planner, reader and editor even though only the
reader is dispatched. One slot leaves this Stage waiting for capacity.
See [Planner placement](../spec/execution/planners.md). These observations measure
mechanics. They give no estimate of routing accuracy or live model cost.
