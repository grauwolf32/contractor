# Taskline commands

Use Python 3.10+ and PyYAML. Install ruamel.yaml for writes and the full test suite. Copy the entire skill directory. The CLI runs locally without a web server. The examples below assume the repository root. See [versioned tasks](versioned.md) for Contractor templates, IDs, additional holds and the project Python.

```sh
taskctl() {
  python3 .agents/skills/manage-project-tasks/scripts/taskctl.py "$@"
}
taskctl stats
taskctl active --all-worktrees --json
taskctl ready --json
taskctl next
taskctl blocked
taskctl explain T-012
taskctl critical-path
```

Each command accepts `--tasks DIR` (default `tasks`) and `--json`. Errors exit nonzero. Read commands do not change the tracker. `next` returns JSON null for an empty queue. `ready` orders pending work by priority, absence of path conflicts, number of direct dependents immediately released, milestone membership and ID. `critical-path` gives a longest remaining chain by task count, including unfinished prerequisites. It makes no time forecast. `active` defaults to this checkout.

## Create and claim

```sh
taskctl new --from-file /tmp/filled-task.yml
taskctl new --kind feature --epic core --title "Display total" --goal "Show the invoice total" --criterion "A blank order shows zero" --test "pytest tests/test_total.py" --affected-path "ui/**"
taskctl claim T-012 --agent feature-invoice
```

For advanced metadata, copy a project template outside the tracker and fill it. Leave `id` empty for allocation. Alternatively provide flags. Interactive creation prompts for missing essential text. Repeat `--criterion`, `--test`, `--manual`, `--depends-on` or `--affected-path` as needed. The short form maps every check to every criterion. Use the template for specific mappings. `project.id_prefix` in index.yml or `--prefix` selects the series. Otherwise the most frequent series is used, defaulting to T. An explicit `--id` must be unused.

The stable agent defaults to `TASKLINE_AGENT` or the current branch. Pass `--agent` explicitly for other identities. Existing `owner` is read as a legacy alias of `assignee`. Conflicting values are invalid. An assignee is coordination metadata, not authentication.

## Checkpoint and resume

```sh
taskctl checkpoint T-012 --agent feature-invoice --completed "API tests passed" --remaining "Check UI" --next-action "Compare the displayed total" --artifact reports/invoice.txt --blocker "Browser unavailable"
taskctl resume T-012 --json
taskctl checkpoint T-012 --agent feature-invoice --clear-blockers
taskctl release T-012 --agent feature-invoice
```

Repeat list flags to supply multiple entries. `--from-file` accepts a YAML mapping of progress fields. Specified lists replace their previous values. Other fields, including project-specific notes, remain. The helper records UTC `updated_at`. Handoffs require making the YAML and relevant artifacts available to the receiving agent. A release keeps progress and returns the task to pending.

## Evidence and completion

Write an evidence file outside the tracker containing the fields **inside** `completion`. Include one result per declared command, including structural checks. Include `regression` for a defect.

```yaml
summary: "An empty invoice displays zero."
verified_at: "2026-10-25"
tests:
  - command: pytest tests/test_total.py
    result: passed
    evidence: "All 4 tests passed, including the empty invoice."
regression:
  before: "Empty invoice displayed NaN in the browser."
  after: "The same invoice displayed 0 and the regression test passed."
```

```sh
taskctl verify T-012 --agent feature-invoice --commit "$implementation" --evidence /tmp/evidence.yml
taskctl complete T-012 --agent feature-invoice --commit "$implementation" --evidence /tmp/evidence.yml
taskctl backlog --check
```

`verify` validates a proposed completion without writing. `complete` rechecks and moves the file to `done/`. Neither command executes tests, creates a Git commit or merges changes. A full existing implementation hash is required by default. `validate` checks metadata and Git objects. `backlog` validates and regenerates the view. `backlog --check` validates the same graph and compares the view in one pass.

## Coordination and recovery

- Git checkouts share local reservations under `refs/taskline/<tracker-key>/<ID>` per repository-relative task folder. The CLI and the managed web editor reserve using a Git compare-and-swap before publishing the YAML. A released ID remains allocated. Separate clones and independent file editors do not participate. Without Git, creation uses exclusive file publication in the local directory. POSIX writers also lock the directory during edits.
- The scanner considers filenames in other linked worktrees, including uncommitted tasks made by older clients. Unchanged active snapshots of merged commits are ignored. Active paths use relative patterns with `*`, `?` or `**`. Intersections are advisory and may be conservative. Status and progress remain in YAML. Branches still need normal Git integration.
- If an ID or claim conflicts, reread `active --all-worktrees` and the task. Release a claim from its original checkout before removing that checkout. If it has already been removed, the same assignee can release from a checkout carrying the in-progress YAML. Never assume a timed-out write failed. Inspect the affected files, Git refs and owner before repairing an interrupted change.
- Writes regenerate `BACKLOG.md`. A manual backlog is protected. If YAML was saved but the view update failed, check the task and run `backlog` once the cause is resolved. After integrating branches regenerate the view from the combined YAML. No atomic transaction spans independent editors, Git refs, YAML and Markdown.
