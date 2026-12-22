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
