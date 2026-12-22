# Reuse a reviewed document in another Run

A Project is the boundary for these selections. Decide what the next
reader needs before the first Run ends.

| Need | Keep | Reader and lifetime |
| --- | --- | --- |
| An unfinished check within this Run | A named working note in an explicitly shared notebook | Readers with that namespace and grant can see later edits. No implicit access from another Run. |
| A decision-time excerpt | A [snapshot](agent-memory.md) of named notes | A normal exact Run artifact. A Project owner must separately retain the approved bytes before the producer is removed. |
| A reviewed result for later work | A declared output with `projectMaterial: true`, or an intentional owner upload | Check the publication outcome and exact Project target. A later successful Run cannot silently overwrite it. |
| Several known roles | Named inputs, optionally verified against a manifest | The new Run gets private forks. Give each stage only the aliases it needs. |
| A variable collection | One explicit material set with original exact descriptors | Server validates membership, scope and visibility before dispatch. The descriptor grants no access by itself. |

## Repeat the selection

The [test](../../tests/e2e/agent_project_material_reuse_test.go) uses an
ordinary disposable Project, a scripted Gateway and the
[named workflows](../../tests/e2e/testdata/agent-material-reuse/workflow.yaml.tmpl).

1. Run A publishes `outputs/report` with room B at 16. Save the exact
   publication target. The owner separately approves a single frozen note
   and uploads it as `approved/context`. The mutable notebook, draft and
   unselected Project file are excluded.
2. Select the reviewed document, explicit edit and approved snapshot.
   The Server records a manifest in a separate private Run. This control
   uses an equal copy of the report. An owner supplies the manifest as an
   additional input. A complete comparison checks all three slots. A
   separate subset comparison checks only the document. Both validate the
   supplied manifest. Equal bytes can match across different owners' forks.
3. Start B with these exact references. After admission, advance the Project
   edit using its current revision in `If-Match`. B still gets the original
   correction and reports B. The reader uses the original writer namespace
   in a different Run. Its attempt to read the private note fails.
4. Read `GET /v1/runs/{runId}/repeat-draft` for the **original** Project
   references and metadata. Compare the Run's `inputs` and the
   `exact/report` and `subset/report` artifacts for the **local** revisions,
   digests, types and byte counts. For a replay, submit the retained original
   references to `POST /v1/projects/{projectId}/runs` under a new key. For
   a deliberate change, select the corrected revision and rebuild the
   comparison manifest. Omitting a revision chooses the head at creation.
5. The fixture deletes only its terminal A. Its published report and
   approved context remain readable. C uses the replacement edit and returns
   C. B still reproduces the earlier decision. Check deletion eligibility
   and [retention rules](../spec/artifacts/projects.md) for other owners.

An omitted required slot returns HTTP 400. A reference to an absent
revision returns HTTP 404. Neither starts a Worker. A content mismatch
stops the comparison stage before the reader.
Keep the original selection separately even when every digest matches.

For one document omit the collection and unnecessary checks. For a
variable Markdown collection see
[the material selection consumer](../../tests/e2e/checked_document_test.go).
`document-compose-materials@2` uses `document-compose@3`. Bind the
set alone as `materials`. It validates the whole selection and composes
only Markdown. The timetable is plain text. Renaming it with a Markdown
extension does not change its type. A set is limited to 32 selected members.
See [Server operations](../spec/execution/server-operations.md) and
[assigned reads](agent-artifact-reads.md).
