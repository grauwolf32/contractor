# Pass a document to another Worker

A timetable says room A at 14 and 16. The amendment changes the room after
15. A writer saves a draft with both old entries. Its notebook suggests room A
and flags the time for review. A new reader must check the actual amendment.

[Workflow](../../tests/e2e/testdata/agent-handoff/workflow.yaml.tmpl) ·
[Roles](../../tests/e2e/testdata/agent-handoff/role.yaml.tmpl) ·
[Process test](../../tests/e2e/agent_document_handoff_test.go) ·
[Choose tools](agent-role-tools.md)

## Reproduce

Prepare the locked Runtime environment with `cd runtime && uv sync --locked`.
From the repository root set `CONTRACTOR_TEST_DATABASE_URL` to a disposable
PostgreSQL database whose user can create databases. Run the following check.

```sh
go test -v -count=1 -tags=e2e -timeout 15m ./tests/e2e -run '^TestAgentDocumentHandoff$'
```

The test starts the real Server and a one-slot Runtime, prepares a temporary
catalog and uses a scripted local Gateway. Each input fits 4 KiB. Each variant
has a distinct Project creation key. A repeat with the same key reopens the
same Project and would contaminate the create-only publication comparison.

| Path | Assigned and read | Expected result | Gateway turns |
| --- | --- | --- | ---: |
| Direct | Original and amendment | Only the late entry moves to B | 4 |
| Draft | Writer reads both. Reader also checks the draft | Same correction | 11 |
| Selected note | Reader additionally checks the frozen snapshot | Private note omitted, late entry B | 12 |
| Changed amendment | Same inputs with a new room | Late entry C despite the old advice | 12 |
| Missing note | Writer saves a draft, selection is incomplete | Snapshot interrupted, no reader | 5 |
| Rejected publication | Reader finishes and the Project write is rejected | Run result C, failed delivery receipt | 11 |

Count one turn per tool request plus the final reply for each Worker.
The Server snapshot consumes no model turns or Worker slots. Each row uses
at most two consecutive Workers. Run with `-v` for the accepted revision and
Project target per attempt. The test compares read references to the named
assignments, checks the exact write receipt before finishing, and checks the
accepted draft, frozen output and destination bytes independently. The reply
is computed from delivered bytes. This checks transport and decision inputs.
It leaves model judgement and production cost unmeasured.

## Choose a boundary

* Give the reader the original and the amendment under distinct input names.
  Use `read_input` for each one. Include the draft only when checking previous
  work. The reader needs no Memory tools.
* Export selected coordination notes with `memory-snapshot@1` when a reminder
  matters. Supply the snapshot like any other named artifact. A missing
  mandatory selection interrupts the operation. The Run follows its failure
  transition. Keep the error and the earlier accepted draft separate.
* Map the accepted result to an output. Mark an eligible output with
  `projectMaterial: true` for automatic publication to an ordinary Project.
  `primary` controls presentation. Check `outputPublications` and open the
  exact target revision. The final case rejects the Project binding inside
  the isolated test database. Run success survives this publication failure.

## Trace a result through a second Run

Open the exact Workflow version in the UI. Expand the producing stage,
then the receiving stage. Compare the input aliases, output bindings,
Worker sessions and material and memory namespaces. Follow the [role
menu](agent-role-tools.md) to check for a reader. A drawn connection
describes the assignment. Access depends on the [allocation and grants](../spec/artifacts/artifact-store.md).
A shared notebook does not make two material namespaces interchangeable.

The [stock comparison](../../tests/e2e/agent_composition_transfer_test.go)
has seven paired [assignments](../../tests/e2e/testdata/agent-composition/matrix.json).
The answer key stays outside the inputs. The direct role reads a stock sheet
and an adjustment. The longer path first saves a draft and an outdated note
saying three. A Server operation freezes the note. A fresh reader receives
the original inputs, draft and snapshot. Its scripted calculation uses the
original Ink row and signed adjustment.

For example, changing the row from four to five with an adjustment of two
changes the accepted result from six to seven. Check the exact input revision
at the read, the output revision in the accepted Stage, and the publication
receipt. The owner selects its exact target in a second ordinary Run.
`artifact-copy@1` consumes it without a model. The test compares the
resulting bytes. The private notebook never crosses this boundary.

| Case | Expected direct result | What the extra handoff must demonstrate |
| --- | --- | --- |
| Base and changed | Six and seven | Advice saying three cannot displace the changed row. |
| No change | Four | Zero is a valid adjustment. |
| Withheld | Unresolved | An absent amount cannot be interpreted as zero. |
| Misleading branch | Six | The delivered draft says 99. The original source still determines the answer. |
| Missing prerequisite | Six | Without the selected note the snapshot interrupts. No result or consumer follows. |
| Occupied target | Six | An owner edit survives. Check the separate Run result and `already_present` receipt. |

Use [assigned reads](agent-artifact-reads.md) for the frozen selection,
[Memory](agent-memory.md) for unfinished checks, [explicit file transfer](agent-file-transfer.md)
for large results and [Project reuse](agent-material-reuse.md) between Runs.
For a fixed copy choose the Server operation. Use [Router or a terminal
choice](agent-routing.md) only for a meaningful selection. A terminal
choice ends the caller's turn. A [fork](agent-continuation.md) shares
an excerpt between sequential reviews in a separate graph. It excludes
owner questions, nested calls, workspace mounts and compaction. Ask the
owner in an isolated author Workflow when a decision is truly missing.

### Rebuild the comparison

Use the disposable environment above. Split the two paths so each has an
independent timeout. The last command requires every assignment exactly
once, even if the logs are reversed.

```sh
set -e
logs=$(mktemp -d)
for path in stock checked
do
  go test -v -count=1 -tags=e2e -timeout 15m ./tests/e2e \
    -run "^TestAgentCompositionTransfer$/^${path}$" > "$logs/$path.log" 2>&1
done
python3 tests/e2e/testdata/agent-composition/report.py "$logs/checked.log" "$logs/stock.log"
```

Each bounded `AGENT_SAMPLE` records the tools actually offered by role,
the invocations, exact read revisions and byte counts, every Stage attempt,
accepted revisions, answer, publication and subsequent consumption.
The [scorer](../../tests/e2e/testdata/agent-composition/report.py) rejects
a missing, duplicate or unassigned case, a substituted read or an extra
attempt. Inspect any such failed run before comparing results. The release
check uses the same scorer on the separate Go report. The timetable examples
and offline Linux calculation have their own denominators.

| Seven assignments per path | Direct | Draft and selected note |
| --- | ---: | ---: |
| Stage attempts, including interrupted | 7 | 20 |
| Interrupted attempts | 0 | 1 |
| Scripted model turns | 28 | 70 |
| Model tool invocations | 21 | 57 |
| Assigned reads | 14 | 38 |
| Text bytes in read results | 104 | 1,208 |
| Repeated reads of the same revision | 0 | 12 |
| Repeated source bytes | 0 | 89 |
| Successful publications and verified follow-up copies | 7 | 5 |
| Publication conflicts | 0 | 1 |

The additional steps preserved five resolved answers, corrected none,
left one pair unresolved and lost one result before the reader. A publication
conflict is counted separately because the Run still returned six.
The withheld case deliberately delivers an unresolved report. The table
counts attempts of the original Runs. The exact follow-up copies are
separate Server operations. There were no retries. Byte counts cover
the text returned by the reads, including the snapshot, before transport
encoding. Provider cost was available for zero of 14 assignments.
Transport bytes and actual model quality remain unknown.

The missing note and occupied target were deliberate failure injections
on the longer path. Their frequencies have no production interpretation.
The examples show where a result can be lost and what the extra steps
cost in this script. They cannot establish that a real model benefits
from a draft or that one strategy is more reliable.

## Which gap to address first

Ranked by the first place the downstream job can fail in these fixtures.

| Priority and classification | Reproduce and affected reader | Action, owner, cost and reopening condition |
| --- | --- | --- |
| 1. Authoring issue | [Unreadable child](../../tests/e2e/testdata/agent-routing/choice.yaml) receives notes with no reader grant. The missing selection also blocks the stock reader. | Workflow author checks required aliases, exact revisions, template tools and slots. A direct reader costs fewer calls. Consider a configuration diagnostic if a valid declared dependency repeatedly fails despite a suitable grant. |
| 2. Supported with explicit delivery | The occupied stock target preserves the owner edit. The timetable rejection leaves the result only in the Run. | Project owner inspects the publication receipt, retains the exact candidate and deliberately selects a new target or reconciles edits. This adds a read and sometimes a new version. Revisit if a consumer cannot recover the candidate under existing retention. |
| 3. Supported with a bounded file | The [preview control](agent-file-transfer.md) loses the late row for the next allocation. | Runtime and Workflow author can publish one file or prepare a folder. This costs storage and a read. Reconsider [stream capture](../proposals/0061-command-output-artifacts.md) only for a named producer unable to write a file. [Selected observation receipts](../../tasks/v566-011-operation-artifacts.yml) have a separate purpose. |
| 4. Unmeasured behaviour | Two [reviewers](agent-continuation.md) share a passage. Extra turns may repeat the initial mistake. | Evaluation owner compares a direct reader with matched extra calls. Each repeated read costs context. Use [the existing replay work](../../tasks/v564-011-replay-frozen-decision-transcript.yml) if decision transcripts are needed. Reopen [general continuation](../proposals/0072-agent-delegation-and-resume.md) only for a specific child that cannot proceed with pinned inputs, a supported join or an owner answer. |

These cases establish no need for a second memory store, a parallel
publication API or a general-purpose session restore operation. They identified
a missing presentation of existing bindings in Workflow details. Inspecting
the declaration now helps locate an omitted input. Actual delivery still
requires the Run and Artifact receipts.

### What would justify another Worker

A future paired study would hold the configured model and version, available
tools, sampling policy, input pins and total token and call budgets fixed.
Randomize order within pairs. Include both document families, changed rows,
withheld premises and unseen examples with independently held answer keys.
Compare the direct reader, the proposed handoff and a single-reader recheck
at the same extra-call frequency. Freeze assignment IDs before starting.
Keep failed attempts, refusals, missing measurements and delivery failures in
the denominator. Measure exact read success, changed answers, spoiled correct
controls, unresolved cases, duplicate bytes and cost with coverage separately.
Reject new wrong revisions, lost deliveries or spoiled controls even if a
mean score rises. Require a reproducible gain over the matched recheck within
the same budget before adoption. Use the existing [Eval procedure](evals.md)
and Contractor Eval skill if commissioned. No live model was compared here.
