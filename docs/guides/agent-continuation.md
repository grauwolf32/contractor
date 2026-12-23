# Resolve disagreement or ask the owner

Start with [one reader](agent-handoff.md) when a supplied amendment
determines the answer. Ask for another reading only when there are two
specific questions to examine. A preference that only the owner can supply
belongs in a separate author Workflow.

## Two independent readings of the originals

Use [independent-document-review@1](../../configs/workflows/independent_document_review.yaml)
for a disputed question about a plain text or Markdown document. Set
`question`, supply `source` and optionally `amendment`. The two isolated
readers run in sequence. Both receive the same pinned originals. The second
has no first report in its assignment or conversation. The final reader
gets both reports and the originals, checks the passages and writes the
Run output `report`. Missing premises can leave an unresolved answer.
Use one reader for a simple lookup to avoid two additional model sessions.

This separates assignments and histories. The general artifact reader
still has its ordinary Run permissions (ART-R83). Use this for a second
opinion, never for confidentiality between readers. The
[process check](../../tests/e2e/agent_independent_review_test.go) varies the
decisive row and omits the amendment. Its scripted Gateway checks delivery
and the effect of the changed row. Agreement rates on live models are unknown.

## Two reviews of one excerpt

The [five paired cases](../../tests/e2e/testdata/agent-continuation/cases.json)
change the initial advice and effective day independently, then withhold
the day. Only the excerpt enters the Run. The answer key stays in the test.
The [process example](../../tests/e2e/agent_disputed_handoff_test.go)
uses two sequential branches of [this Workflow](../../testdata/context-fork/fork.yaml)
and changes the join policy in separate catalogs.

| Position | Available information | Extra reads per case |
| --- | --- | ---: |
| Author | Assigned source. The first complete read batch closes the turn. | One 26-byte excerpt |
| Editor | A quote of the same excerpt. Records the initial opinion and the effective clause. | None |
| Architect | That same quote in an isolated review. Gives the opposite opinion. | None |
| Fresh join | Ordered inputs `branch_1` and `branch_2`. No original conversation. | Two reports totaling 33 bytes |
| Author join | The original conversation plus the same two named results. | Two reports totaling 33 bytes |

Both branches start without input bindings and can only write their
own result in this example. The reports carry the information forward.
The fresh join has to rely on the editor's extracted clause. A missing
or untrustworthy extraction calls for a new check against the actual source.
The resumed join still sees the excerpt. Neither gets a transcript of the
other reviews. Giving both branches the same passage supplies only one
source, even if they agree.

For each policy the five examples require 45 scripted model turns and
15 input calls. The initial opinion is preserved twice, corrected twice
and spoiled zero times. Both policies leave one case unresolved because
the effective day is absent. A missing required review stops before the
join in `TestConversationFork/missing`. That is a delivery failure, excluded
from the five completed decisions. The counters cover logical returned
text and calls. Transport overhead, billed tokens, live cost and the
probability of a model improving its answer are unknown.

## A decision only the owner can make

The [author Workflow](../../testdata/human-input/author.yaml) has one
mandatory report. The source supplies a fact about rivers, while the
output format is unspecified. The [automated owner](../../tests/e2e/worker_checkpoint_test.go)
replies `both` to the exact outstanding request. No owner message leaves
the test. Compare `TestLiveAuthor/live` for the held allocation with
`TestWorkerAskHumanAcrossProductionProcesses` for immediate slot release.
The former continues in one attempt. The latter restores the conversation
after a wait and has three attempts. In both paths the question belongs
to the original operation. The resumed author sees one answer and writes
the combined report once. A replay uses the same request and idempotency
key. The independent direct Run in the release control is separate work.

Check Run state and the outstanding request before answering. Releasing
a slot is different from expiring the owner's deadline. On cancellation
or expiry there is no invented answer or accepted replacement report.
[Recovery checks](../../internal/scheduler/worker_checkpoint_postgres_test.go)
cover cancellation before and after a reply and an expired answer.
`TestCheckpointFaults` checks replay, cleanup and the unrelated Run.

Use the [supported graphs](../spec/configuration/workflows.md) separately.
Fork requires isolated Workers, explicit grants and timeouts, an exact
author match for resume and ordered branch outputs. It cannot combine
with owner questions, compaction, workspace mounts, nested calls or an
Audit. A terminal selector also has its own [control flow](agent-routing.md).
