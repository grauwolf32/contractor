# Project and document-generation Workflows

[Documentation index](../README.md) · [Local stack](local-stack.md)

These examples use Workflow versions from the
[configuration catalog](../../configs/README.md). Start the local Server and set
`CONTRACTOR_API_TOKEN` to its bearer token. Run commands from the repository
root; the HTTP examples also need `curl`, `jq` and Git.

- [Reusable Project workspace](#project-workspace-walkthrough)
- [Merge independent document edits](#merge-independent-document-edits)
- [Review and apply Run outputs](#review-and-apply-run-outputs)
- [Engagement for an ordinary Run](#engagement-policy-for-an-ordinary-run)
- [Incremental document generation](#incremental-document-generation)
- [OpenAPI from source](#openapi-from-a-standalone-run-workspace)
- [Runtime prerequisites](#runtime-workspace-requirements)
- [Compare and apply a saved OpenAPI contract](#compare-and-apply-a-saved-openapi-contract)
- [LikeC4 from source](#likec4-from-a-standalone-run-workspace)
- [Reuse analysis reports](#reusing-explicit-analysis-reports)
- [Budgets and cancellation](#worker-invocation-budgets)

For automated verification, see [testing](../testing/README.md).

## Project workspace walkthrough

Open the independent UI, choose **Projects**, and create a Project. The Project
detail page is the reusable workspace; creating a Project does not start a Run
and a standalone Workflow remains available from **Workflows**.

Use the **Sources** shortcut to upload a ZIP to a stable Project binding such as
`sources/service`. Optional **OpenAPI**, **LikeC4**, **Docs**, **Diffs**, and
**Other** shortcuts only prefill namespace and media type—the identity remains
editable and arbitrary Project artifacts are allowed. Skills remain global
UserScope artifacts and are managed from **Skills**, never copied into a
Project.

The **Recommended Workflows** panel enables only Workflows whose required input
media types can be satisfied by current Project bindings. Select
`openapi-from-workspace@10` or `likec4-from-workspace@9`, review the exact
revision chosen for each input, and start the Project Run. While it is active,
the same Run appears in the top-level **Queue** with its safe Project identity.
Queue is a lifecycle read model, not a second scheduler or a promise of numeric
position.

After success, check publication status on the Run. Only outputs marked
`projectMaterial: true` are eligible. The Server creates a missing
`outputs/<workflow-output-name>` with lineage to the exact Run revision.
Existing destinations keep their contents. If all eligible primary outputs
already exist, use **All workflows** and **Run again**. An eligible secondary
result such as a patch can be saved too. Technical outputs remain in the Run.
An earlier version without the marker saves nothing automatically.

An optional Project application target is configured from **Application
target**. The URL and RuntimeCredential reference are safe metadata. Basic or
Bearer material is accepted only by the write-only credential form, encrypted
in PostgreSQL, and resolved into allocation-private settings only when the
selected AgentTemplate actually exposes `http_request`. It is never a Project
artifact and is not sent to Planner, unrelated Workers, model requests or UI
query state.

## Check a question against several documents

Choose [`research-open@3`](../../configs/workflows/research_open_v3.yaml)
in a Project. Select a plain-text question under `goal` (up to 4096 bytes)
and confirm 1–31 files under `materials` (UTF-8 plain text, Markdown or
JSON as text, 32 KiB total). For example, ask whether an event was
approved and supply both a meeting log and a revised notice.

The designer proposes a question. The inspector sees the question and
the document list. The assessor compares the answer to earlier predictions.
After up to three turns a separate reviewer checks the original documents.
Inspect `outputs/result` for the decision and `evidence`. To verify an
excerpt, open its `passage.origin` revision or its retained Run copy
`passage.member`. Slice the original bytes from `start` up to, excluding,
`end` before decoding UTF-8. The same document can be cited several times.
An insufficient result records unresolved evidence. For an inquiry with
one text and the original tool menu, use
[`research-open@2`](../../configs/workflows/research_open_v2.yaml).

## Assemble Markdown from a mixed selection

Choose [`document-compose-materials@2`](../../configs/workflows/document_compose_materials_v2.yaml)
when you have an exact selection containing both Markdown and other files.
In the Project form, select the files under `materials`, check the revision
of each file and confirm each one. The Run retains the selection privately.
Opening repeat setup shows those same revisions even if a newer one exists.

An API client can send the following field in the Project Run request.
Replace the example revisions with exact values from the Project inventory.

```json
{
  "materialSets": {
    "materials": [
      {"namespace":"docs","name":"02-notes","revision":"rev-notes"},
      {"namespace":"docs","name":"01-introduction","revision":"rev-intro"},
      {"namespace":"docs","name":"data.md","revision":"rev-data"}
    ]
  }
}
```

Include at most 32 refs per list and 32 distinct materials across all inputs.
Omit an unused optional set or pass `[]` to bind an empty set. A required
set needs at least one member. If you already have an `application/json`
revision of [`contractor.material-set.v1`](../spec/configuration/workflows.md),
bind that descriptor through `artifacts.materials` and omit the list.

For example, select `docs/02-notes` and `docs/01-introduction` as
`text/markdown` and `docs/data.md` as `text/plain`. The resulting `document`
contains the introduction followed by the notes. The extension of `data.md`
does not override its media type. Each section cites its original revision
and digest. Exact duplicates appear once. Distinct revisions stay separate.

The entire selection must be valid, including the files that will be skipped.
If no Markdown matches, choose a different selection. The Run produces no
empty document. For a custom order, bind two or three Markdown inputs directly
in the [`document-compose@3` Workflow](../../configs/workflows/document_compose_v3.yaml).

## Merge independent document edits

If you already have a successful Run output, you can [use it directly](#review-and-apply-run-outputs). The example below covers three documents already in the Project.

For JSON objects, choose [`document-merge-json@1`](#merge-json-objects). For YAML or an array at the root of a JSON document, choose `document-merge@4` for line-based edits with syntax validation.

In this Markdown example, two Runs start from the same revision of `docs/shared`. The first changes
the introduction. You accept it as the new revision. The second changes the
conclusion. Use `document-merge@3` to keep both edits and review the change
against the version you would replace. The two stages run entirely on Server.

1. Keep the original revision available as `base`. Select the current revision
   as `left`. Select the second Run's complete proposed document as `right`.
   All three must be Project artifacts of the same type. If automatic output
   publication reports `already_present`, fetch the exact result from the
   producing Run and upload it under a distinct Project name using
   `If-None-Match: *`. The existing Project output may belong to another Run.
2. Send `POST /v1/projects/{projectId}/runs` with a fresh `Idempotency-Key`
   and a body like this. Replace the three revision placeholders with actual
   revisions. The Server trusts your choice of ancestor.

   ```json
   {
     "workflow": "document-merge@3",
     "parameters": {},
     "artifacts": {
       "base":  {"namespace": "docs", "name": "shared", "revision": "original-revision"},
       "left":  {"namespace": "docs", "name": "shared", "revision": "current-revision"},
       "right": {"namespace": "docs", "name": "proposal-b", "revision": "proposal-revision"}
     }
   }
   ```

3. After success, read `merge_patch` and `merged_document` with
   `GET /v1/runs/{runId}/artifacts/outputs/{name}`. The patch compares
   `left` to the result. An empty patch means the proposal adds no changes.
   Review the result and validate structured documents before accepting them.
4. To adopt, send the merged bytes to
   `PUT /v1/projects/{projectId}/artifacts/docs/shared` with the original
   `Content-Type` and `If-Match: "current-revision"` using the exact revision
   selected as `left`. On HTTP 409, re-read the head and merge again before
   accepting. Repeat with the same base for further proposals derived from it.

The merge preserves line endings and handles Markdown, plain text, LikeC4,
YAML and JSON as UTF-8 text. Distinct changes to one line or insertions at the
same position can conflict. The failed Run reports `conflict` without writing
a partial document. Resolve the conflicting edits before submitting a new
proposal. See [document merge rules and limits](../spec/execution/server-operations.md#document-and-artifact-transformations).

## Review and apply Run outputs

Suppose Runs A and B started with the same Project artifact `docs/guide`.
You reviewed A and accepted it. B finished later with an independent change.
You can now rebase B directly from its frozen output, even if its automatic
publication says `already_present`. No download or upload is needed.

1. Get B's successful Run with `GET /v1/runs/{runId}`. Use its Run ID and
   the name and revision under `outputs`. Use the **Run output revision**,
   which can differ from the Project publication revision.
2. Select the current revision of `docs/guide` and start a Project Run with
   `POST /v1/projects/{projectId}/runs` and a fresh `Idempotency-Key`.
   Substitute your IDs, output name and exact revisions in this example.

   ```json
   {
     "workflow": "document-rebase@2",
     "parameters": {
       "source_run": "run-b",
       "source_output": "merged_document",
       "source_revision": "run-b-output-revision"
     },
     "artifacts": {
       "current": {"namespace": "docs", "name": "guide", "revision": "head-after-a"}
     }
   }
   ```

3. Review `outputs/rebase_patch` and `outputs/rebased_document` on this Run.
   The patch shows what would change relative to `head-after-a`. Check the
   document with its own format validator when appropriate. For an empty
   patch, there is nothing to adopt.
4. To accept, start another Project Run with a new key. Keep the exact same
   `current` revision and select the **rebase Run's output**.

   ```json
   {
     "workflow": "document-apply@1",
     "parameters": {
       "source_run": "rebase-run",
       "source_output": "rebased_document",
       "source_revision": "rebased-output-revision"
     },
     "artifacts": {
       "current": {"namespace": "docs", "name": "guide", "revision": "head-after-a"}
     }
   }
   ```

5. Read `outputs/apply_report` for the previous and published Project
   revisions and the exact source. You can apply an original contribution
   directly if its base is still current. If the head moves, the apply Run
   fails with `conflict`. Rebase and review against the new head before
   trying again. An accepted write persists even if a later Stage fails.

Both operations require an eligible output of a successful ordinary Run in
the same Project. The merge and rebase Workflows publish the document and
review patch. Their status reports and the apply confirmation stay with the
Run. Applying changes only the selected destination.
The Server looks up the original Project input with the target namespace
and name. If the source used multiple distinct revisions, set the parameter
`base_input` to the input slot that the proposal builds on. For instance,
choose `"base_input": "left"` when applying the result of a three-way merge
that used both `base` and a newer `left` revision of the same document.
If there is no matching original input, use an explicit three-way merge.

### Merge JSON objects

For three JSON objects, use
[`document-merge-json@1`](../../configs/workflows/document_merge_json.yaml).
Select the common `base`, current `left` and proposed `right` as exact
`application/json` revisions. A single line can contain both changes.

| Selection | Content |
| --- | --- |
| `base` | `{"name":"A","count":1}` |
| `left` | `{"name":"B","count":1}` |
| `right` | `{"name":"A","count":2}` |
| `merged_document` | `{"count":2,"name":"B"}` |

Review `merge_patch` against `left`. A changed result uses compact JSON,
sorted keys and a final newline. An unchanged result preserves the current
bytes. Nested objects merge by key, arrays as a whole. Deleting a key
differs from setting it to `null`. Numbers retain their spelling, including
the distinction between `1` and `1.0`. Incompatible edits stop before
release. If you accept the result, select the exact `merged_document` in
`document-apply@1` and use `base_input=left` with that current revision.
A moved head requires a fresh review.

### Handle conflicting edits

For line-based JSON or YAML edits, choose `document-merge@4` or `document-rebase@3` to check
the exact result before creating a patch. A clean line merge can still
produce duplicate keys. On syntax failure read the intermediate document in
the Run. The validation stage stops before release. On success the Run keeps
`validate/report` and releases the checked bytes unchanged. Review the patch
and adopt the result separately. These checks cover syntax only.

For a checked ZIP, pass `source`, `document` and an independent JSON manifest
with exactly those two entry names to `artifact-archive@4`. A match covers
the bytes, length and media type. Anyone can supply a manifest, so establish
its origin independently. The ZIP carries a fresh manifest for this Run.

`document-merge@3` accepts the same inputs as v1 and returns an additional
`merge_report`. It and `document-rebase@2` stop on content conflicts. Read the
failed Run's report with `GET /v1/runs/{runId}/artifacts/merge/report` or
`GET /v1/runs/{runId}/artifacts/rebase/report`. The report lists conflict
locations and both replacements. Compare `conflictCount` with the length of
`conflicts` and check each side's `truncated` flag before using the previews.

In a custom Workflow, you can route this outcome to a handling Stage.

```yaml
on:
  succeeded: {next: review}
  conflict: {next: resolve}
  failed: {fail: {}}
  interrupted: {fail: {}}
```

For a merge Stage using the shipped bindings, select
`{namespace: merge, name: report, required: true}` as context in `resolve`.
The handling path must provide any required Workflow outputs before success.
A stale `document-apply@1` can also use `on.conflict`, but has no edit report.
Without a handler the ordinary interrupted action runs. See the
[operation contracts](../spec/execution/server-operations.md#review-rebase-and-adoption).

## Engagement policy for an ordinary Run

A custom HTTP Workflow can declare one engagement-only input. Its name is
arbitrary; the following example uses `network_policy`:

```yaml
spec:
  inputs:
    network_policy:
      required: true
      mediaTypes: [application/vnd.contractor.engagement+json]
```

Upload a valid `contractor.engagement.v1` document with that media type, then
bind its ArtifactRef through the ordinary create request:

```json
{
  "workflow": "my-http-check@1",
  "artifacts": {
    "network_policy": {
      "namespace": "policies",
      "name": "test-environment",
      "revision": "<uploaded-revision>"
    }
  }
}
```

Use `POST /v1/runs` with a UserScope source or
`POST /v1/projects/{project_id}/runs` with a source in that Project. No Audit
is required. The Workflow chooses its HTTP tools; Server validates the policy
and any supplied identity credentials, pins the exact input and prepares the
controlled allocation. The slot need not appear in Stage context for this
policy to apply. Workflows with uncontrolled network tools are rejected when
an engagement is selected.

Changing the source or editable Run input after creation does not change the
accepted policy. HTTP limits apply independently to each allocation. Target
credentials must be chosen explicitly through `credential_id`; Project default
authentication does not add identities to an engagement. A policy document alone
does not hold its credentials: active Runs and unreleased allocations do.
See [RUN-R112–115](../spec/execution/runs.md#RUN-R112) and the
[engagement document contract](../spec/audits/audits.md#AUD-R241).

## Incremental document generation

Use **OpenAPI from workspace 11** or **LikeC4 from workspace 10** for new
documentation. Select one source ZIP revision and optionally a seed. Use
[Project discovery](#reusing-explicit-analysis-reports) once per source revision
when an overview helps orient both builders. Neither cycle starts that Audit.
The overview is optional and cannot certify coverage.

| Workflow | Seed | Stable output | Limit reached |
|---|---|---|---|
| `openapi-from-workspace@11` | `existing_openapi` | `openapi` | `draft_openapi` |
| `likec4-from-workspace@10` | `existing_likec4` | `likec4` | `draft_likec4` |

**Choose the document you want to update.** In an ordinary Project Run,
each accepted pass adds a version to that same Project material, starting
with the first pass. For a new document, leave the seed empty. The first
pass creates `outputs/openapi` or `outputs/likec4`. If that name already exists,
select its exact current version as the seed. A concurrent change stops
the Run with a conflict. Review the Run copy before reconciling changes.

A saved version may still be incomplete. If a later pass fails or the Run
is cancelled, open the Project material history and use its last checked
version to start again. The stable and draft outputs below describe the
Run result. They do not create a second Project material.

1. The first Worker prepares a valid batch. Each of up to eight further Workers
   gets the last checked document and the same pinned source in a fresh session.
   A pass can compact its context. Compaction never counts as a new pass.
2. OpenAPI checks method and path pairs, contract content and known source gaps.
   A changed schema or response keeps the cycle running even with zero new paths.
   LikeC4 compares compiled elements, relationships, views and their visible graph.
   Rearranging the diagram alone does not extend the cycle.
3. A quiet repeat can finish when the current validation passes, the Worker
   reports no remaining scope and no known coverage blocker remains. An invalid
   document or validator failure cannot count as a quiet pass. A partial batch
   may still have missing source declarations. Unsupported code can escape
   static coverage. Review the result before relying on completeness.
4. Inspect the Worker artifacts `initial/progress` and `rN_builder/progress`
   for N starting at 1. They record the exact revisions, metrics, checked scope,
   remaining work and reasons. The next Worker reviews the cumulative document
   afresh. Stop decisions are read on repeat passes only.
5. Check the actual output slot even on success. A limit exit publishes only
   the draft. Continue by selecting its exact revision as the next seed.
   On failed runs, inspect the last successful batch and its progress. A newer
   unverified edit may also exist. Do not select it automatically.

To pass scope across Workers, choose one of two opt-in variants for each
format. They use the same builder, stop rule for document changes and draft
exit as the primary versions.

| Handoff | OpenAPI | LikeC4 |
|---|---|---|
| Document | `openapi-from-workspace@11` | `likec4-from-workspace@10` |
| Document and last review | `openapi-with-reminder@2` | `likec4-with-reminder@2` |
| Document, last review and unfinished groups | `openapi-with-groups@2` | `likec4-with-groups@2` |

The reminder can forget earlier omissions. Groups stay open until the Worker
checks them or explicitly excludes them with a reason. Check the final
builder's `progress.openGroups`, `resolutions` and `remaining` when reviewing
a draft. The list records only groups the Worker has identified. Starting
a new Run from a document starts a fresh review without the old scope.
Use a separate source inventory to measure coverage.

The incremental versions publish one document per successful Run. For a separate
manifest, validation report and comparison in the single-session path, select
`openapi-from-workspace@9` or `likec4-from-workspace@8`. Existing Runs retain
their exact Workflow versions.

## OpenAPI from a standalone Run workspace

Use `openapi-from-workspace@10`. A batch can edit up to eight paths per write.
Supply a reviewed seed for incremental additions. Intentional removal or
replacement of a prior operation requires a corrected seed or a fresh build.

The Runtime Agent host must have `vacuum` on its `PATH`:

```shell
command -v vacuum
vacuum version
```

Create a ZIP with normalized relative entries. For a Git project without
tracked symbolic links, `git archive` is the simplest safe option; it includes
only the committed tree, so commit or otherwise package intentional local
changes first.

```shell
export PROJECT_ROOT='/absolute/path/to/project'
export SOURCE_ZIP='/tmp/contractor-project-source.zip'
git -C "$PROJECT_ROOT" archive --format=zip --output="$SOURCE_ZIP" HEAD
```

Workspace hydration deliberately rejects path traversal, absolute/backslash
paths, duplicate entries, symbolic/special entries, encrypted members and
configured file/archive limits.

This CLI example intentionally exercises the standalone path. Upload the source
as a UserScope artifact; the Run creation transaction copies
the exact revision to `inputs/source`; Workers never read the UserScope binding
directly. For reusable ProjectScope inputs and automatic output publication,
upload the source and optional seed into the Project, then submit their exact
ProjectScope refs to `POST /v1/projects/{project_id}/runs` as in the Project flow.

```shell
SOURCE_REF="$(curl --fail --silent --show-error -X PUT \
  -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
  -H 'Content-Type: application/zip' -H 'If-None-Match: *' \
  --data-binary "@$SOURCE_ZIP" \
  http://127.0.0.1:8080/v1/artifacts/projects/project-source | jq -c .artifact)"
```

An existing OpenAPI 3.0/3.1 YAML or JSON document is optional. When supplied,
the build Stage reads its exact input revision and creates an independent
`initial/openapi` Run binding; the uploaded UserScope value is never mutated.

```shell
OPENAPI_SEED_REF="$(curl --fail --silent --show-error -X PUT \
  -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
  -H 'Content-Type: application/yaml' -H 'If-None-Match: *' \
  --data-binary '@/absolute/path/to/openapi.yaml' \
  http://127.0.0.1:8080/v1/artifacts/projects/existing-openapi | jq -c .artifact)"
```

Submit a Run with the optional seed:

```shell
RUN_ID="$(jq -n \
  --argjson source "$SOURCE_REF" \
  --argjson seed "$OPENAPI_SEED_REF" \
  --arg objective 'Document the implemented public HTTP API' \
  '{workflow:"openapi-from-workspace@10",parameters:{objective:$objective},artifacts:{source:$source,existing_openapi:$seed}}' | \
  curl --fail --silent --show-error \
    -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
    -H "Idempotency-Key: openapi-run-$(date +%s)" \
    -H 'Content-Type: application/json' --data-binary @- \
    http://127.0.0.1:8080/v1/runs | jq -r .runId)"
```

For a new document, omit `existing_openapi` and build the artifact map as
`{source:$source}`. Poll `/v1/runs/$RUN_ID`; after success, check the
output slot and use `draft_openapi` below for an exhausted Run.

```shell
curl --fail --silent --show-error \
  -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
  "http://127.0.0.1:8080/v1/runs/$RUN_ID/outputs/openapi" \
  --output /tmp/generated-openapi.yaml
```

After publication, choose the exact `outputs/openapi` revision as `after`
in `openapi-diff@2`, alongside a previous contract as `before`. A user-uploaded
JSON contract works too. These inputs survive deletion of the builder Run.

### Runtime workspace requirements

Each builder receives a private workspace hydrated from the exact selected
source revision. The Server carries the exact selected document between passes.
Use a Runtime with local workspace storage and the corresponding CLI,
`vacuum` or `likec4`, available at startup. The direct builders do not
require a general project graph or a discovery Run.

Enable local storage by adding these flags to the complete Runtime command in
the [local-stack guide](local-stack.md#start-a-runtime-agent). Memory storage is
available for other Workflows that do not require the local graph tools:

```shell
# Disposable files below a dedicated local root; binary ZIP members are retained.
contractor-runtime \
  --workspace-storage local \
  --workspace-work-root /var/lib/contractor/project-workspaces \
  ...

# Isolated in-process storage; binary ZIP members are intentionally skipped.
contractor-runtime --workspace-storage memory ...
```

The optional `--workspace-max-files`, `--workspace-max-expanded-bytes`,
`--workspace-max-managed-text-bytes`, and `--workspace-max-file-bytes` flags
replace backend defaults. They are probed and advertised at registration and
cannot change for the lifetime of that Runtime process. Physical workspace
paths never cross the private Runtime boundary. Direct-mode edits affect only
the disposable hydrated copy; overlay-mode changes become durable only through
the Workflow-declared state/diff Artifact slots.

Text tools operate on managed text files. Binary members may be retained by
local storage, but text tools cannot edit them. Command execution requires the
separately enabled [Podman sandbox](../../runtime/PODMAN.md) and an explicit
`code-execution@1` tool selection; the overlay Workflows described here do not
select it. Allocations, including Router siblings, exchange exact exported
artifacts rather than sharing a live workspace. Keep the local `workRoot` private to the Runtime OS identity: a
same-UID process with write access is part of that host's trust boundary.

## Compare and apply a saved OpenAPI contract

Use **All workflows** in an existing Project with a saved `sitemap/map` and an
OpenAPI document. Both Workflows run on Server using saved bytes. They require
no Runtime, model, proxy or connection to the API.

| Workflow | Run outputs | Effect on `sitemap/map` |
| --- | --- | --- |
| `sitemap-openapi-reconcile@3` | `outputs/sitemap_comparison` and `outputs/sitemap` | Leaves the Project map unchanged |
| `sitemap-openapi-apply@2` | `outputs/sitemap_publication` with the exact `publication` reference | Updates the selected contract in the Project map |

First run the comparison. Select the full **sitemap/map** revision as
`sitemap` and the saved JSON or YAML contract as `openapi`. A context snapshot
with selected paths cannot stand in for the full map. Set `origin` to the
absolute base URL including any prefix, for example `https://example.test/api`
for a contract with `/items` and a saved path of `/api/items`. The OpenAPI
`servers` list does not choose this value. Supply a stable `contract` name,
for example `inventory`. Use the optional `deployment` to distinguish deployments
of that contract. Changing either identity creates a distinct source.

For the Project Run API, send a request like this to
`POST /v1/projects/{projectId}/runs` with a fresh idempotency key and the
actual saved revision IDs.

```json
{
  "workflow": "sitemap-openapi-reconcile@3",
  "parameters": {
    "origin": "https://example.test/api",
    "contract": "inventory",
    "deployment": "staging"
  },
  "artifacts": {
    "sitemap": {"namespace": "sitemap", "name": "map", "revision": "map-revision"},
    "openapi": {"namespace": "contracts", "name": "api", "revision": "contract-revision"}
  }
}
```

Read the Run's report and review the separate map. The report counts retained
members and declared operations. Each observation difference names the saved
member and its structural selection where present. Check `omittedDifferences`
and `limitations` before interpreting the summary. It holds at most 32 entries
and 128 KiB. Both Workflows build a complete candidate map. A contract exceeding
2 MiB, more than 256 total rules, or regrouping more than 64 members into one
group can prevent the comparison and publication.

To apply the reviewed contract, start a new Run with
`sitemap-openapi-apply@2`, a new idempotency key and the **same original
inputs and parameters**. Keep the original `sitemap/map` revision selected,
even if `outputs/sitemap` appears as another compatible input. Independent
observations can arrive during the review. The report compares the selected
inputs and `publication` identifies the map actually saved. If the selected
source or manual edits changed, review a fresh comparison before applying.
The comparison and candidate map can be saved under Project `outputs/`.
The apply confirmation stays with its Run. Check that Run to see the exact
map revision written.

### What a saved selection keeps

In **Materials**, look for **Sitemap** for a full map or **Sitemap snapshot**
for a saved selection. Open the snapshot preview to see how many route groups,
concrete paths and file references it contains. Expand **Technical details** for the
original map revision. The preview reads only the saved document.

A selected snapshot (`application/vnd.contractor.project-sitemap-context+json`)
records the chosen entries and their source revision. It stays a selection
even when it contains every group. Both OpenAPI Workflows reject that file
in the `sitemap` slot with HTTP 400 `invalid_request` before creating a Run.
Choose the original full `sitemap/map` revision. If it has expired, review a
new comparison against a retained revision.

When a snapshot is published as a Project document and later selected as an
ordinary input, the receiving Run gets the saved JSON exactly as published.
References inside that JSON do not copy the files they describe. Deleting the
producing Run leaves the published document and any existing input copies
intact. The producing Run's private attachments can disappear, and its hold
on the source map ends. Keep any files that need an independent lifetime as
separate Project materials.

## LikeC4 from a standalone Run workspace

Use `likec4-from-workspace@9` for either a new model or an existing draft.
The builder works by subsystem and checks the compiled views after edits.
Select a [project report](#reusing-explicit-analysis-reports) for orientation
when one is available. The only required input is the source ZIP.

Install the LikeC4 CLI directly on every Runtime Agent host and make it visible
on `PATH`. The Runtime never invokes `npx` or downloads a validator while a Run
is executing.

```shell
command -v likec4
likec4 version
```

Create and upload `SOURCE_REF` with the safe ZIP procedure in the OpenAPI
section above. A pre-existing single-file model is optional. When supplied, the
build Stage copies its exact revision into `initial/architecture`; it never
modifies the UserScope artifact. Both the canonical LikeC4 media type and plain
UTF-8 text are accepted as seeds and normalized to `text/vnd.likec4`.

```shell
LIKEC4_SEED_REF="$(curl --fail --silent --show-error -X PUT \
  -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
  -H 'Content-Type: text/vnd.likec4' -H 'If-None-Match: *' \
  --data-binary '@/absolute/path/to/architecture.c4' \
  http://127.0.0.1:8080/v1/artifacts/projects/existing-likec4 | jq -c .artifact)"
```

Submit a Run with the optional seed:

```shell
RUN_ID="$(jq -n \
  --argjson source "$SOURCE_REF" \
  --argjson seed "$LIKEC4_SEED_REF" \
  --arg objective 'Model the implemented architecture and trust boundaries' \
  '{workflow:"likec4-from-workspace@9",parameters:{objective:$objective},artifacts:{source:$source,existing_likec4:$seed}}' | \
  curl --fail --silent --show-error \
    -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
    -H "Idempotency-Key: likec4-run-$(date +%s)" \
    -H 'Content-Type: application/json' --data-binary @- \
    http://127.0.0.1:8080/v1/runs | jq -r .runId)"
```

For a new model, omit `existing_likec4` and use
`artifacts:{source:$source}`. Poll `/v1/runs/$RUN_ID`; after success, check
the output slot and use `draft_likec4` below for an exhausted Run.

```shell
curl --fail --silent --show-error \
  -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
  "http://127.0.0.1:8080/v1/runs/$RUN_ID/outputs/likec4" \
  --output /tmp/generated-architecture.c4
```

Use a compilable standalone seed. Check interaction direction and coverage of
each subsystem. A deliberate removal of a prior element, relationship or view
requires a corrected seed or fresh build.

## Reusing explicit analysis reports

For a reusable analysis bundle, run `openapi-from-workspace@8`,
`likec4-from-workspace@7` or their Streamline variants at `@5` in the Project.
Select the exact `dependency_report`, `project_report` and `analysis_manifest`
from this build together with the original source for `openapi-from-analysis@5`
or `likec4-from-analysis@5`. The check compares the actual contents, sizes and
types of all three inputs, even after the builder Run has been deleted.
Mixing reports from different builds can fail the check. The verification
itself remains Run-local.

For a separate overview with human review, use an Audit.

1. When a project overview is useful, start the **project-discovery@2**
   AuditProfile on the exact Project `source` ZIP. Its single supporting
   Task runs `project-discovery@2` and retains one Markdown `project_report`.
   It does not submit OpenAPI or LikeC4 work. You can skip this Audit.
2. Review the overview. Publish the exact accepted Audit material to its
   Project with `POST /v1/projects/{projectId}/audit-material-publications`.
   From a material with `can_publish: true`, use its `key` as `materialKey`
   and its exact `material.ref` as `source`. Supply the owning `auditId`
   and a destination such as `analysis/project`. Use a fresh idempotency key and
   `If-None-Match: *` for creation. Replacing a prior publication requires
   its exact target revision in `If-Match`. Publication preserves the source
   material after Audit deletion.
3. For each desired Project Run, select the same source revision, then
   optionally bind the published Markdown revision as `project_report`.
   A separate `dependency_report` may be supplied independently. Neither
   builder searches previous Runs, selects a latest report or launches
   discovery. Verify the report belongs to the source you selected.

For example, with `SOURCE_REF` and `REPORT_REF` set to the chosen Project
bindings (namespace, name and revision), the following constructs the Run
request for OpenAPI. Change the selector to `likec4-from-workspace@9` for
a model. Omit the report entry for source-only generation.

```shell
jq -n --argjson source "$SOURCE_REF" --argjson report "$REPORT_REF" \
  '{workflow:"openapi-from-workspace@10",parameters:{},artifacts:{source:$source,project_report:$report}}'
```

## Worker invocation budgets

Worker ModelPolicies declare `maxModelCalls`, `maxToolCalls`, and
`maxTotalTokens` in addition to per-response `maxOutputTokens`. The Runtime
applies the cumulative limits to one Worker A2A invocation, including its
mandatory tool-free result-finalizer call after an ordinary terminal response.
Model and tool capacity is checked before starting the next operation. Provider
`total_tokens` is accumulated
after each response; a response that crosses the limit cannot execute its tool
call. Missing usage is reported as unavailable and model/tool limits remain
active.

Budget exhaustion returns a retryable failed Worker result with stable code
`worker_budget_exhausted`. The Worker report includes configured and observed
limits plus `model_calls`, `tool_calls`, or `total_tokens` as the exhausted
dimension, without retaining prompts or payloads. Workflow `maxAttempts` still
owns whole-Stage retry and the Server Planner deadline remains the outer wall
limit. Tune the YAML policy and create a new policy digest; do not patch Runtime
constants or treat `maxOutputTokens` as a cumulative ceiling.

Cancellation is an idempotent durable request. It interrupts an active local
Planner immediately; another Server process observes the same `cancelling`
state while renewing its claim. To cancel instead of waiting for the result:

```shell
jq -n --arg reason 'no longer needed' '{reason:$reason}' | \
  curl --fail --silent --show-error \
    -H "Authorization: Bearer $CONTRACTOR_API_TOKEN" \
    -H 'Content-Type: application/json' --data-binary @- \
    "http://127.0.0.1:8080/v1/runs/$RUN_ID/cancel"
```

The response is `202 Accepted` while bounded cleanup is in progress and `200 OK`
when the Run was already terminal. Repeating the request never replaces
the first cancellation reason or changes a successful terminal Run.

Using a real LiteLLM/provider is deliberately opt-in. Publish its non-secret
endpoint as an exact `LLMGatewayConfig`, publish model aliases and bounds as
exact `ModelPolicy` documents, then select them independently for Planner and
Workers through Workflow `spec.executionConfig`. For local bootstrap, the Worker and Planner
may use the separately named `development-worker` and `development-planner`
credentials described in the [local-stack guide](local-stack.md). CI and `make test-e2e` use a temporary authored
Gateway manifest and a deterministic fake model rather than an external
provider.
