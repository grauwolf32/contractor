# Versioned tasks in Contractor

The opt-in marker is `tracker_format: versioned-tasks-v1` in `tasks/index.yml`.
Read `AGENTS.md`, `execution_policy`, `tasks/epics.yml`, applicable specifications and
the project templates. Keep the existing backlog layout and directories.
The project checker and Taskline use the same local Python rules.
The web app uses its own bundled copy and never executes project scripts.

## Start with the queue

Run from the repository root with the locked Runtime Python environment.

```sh
taskctl() {
  runtime/.venv/bin/python -B .agents/skills/manage-project-tasks/scripts/taskctl.py "$@"
}
make tasks-check
make tasks-active
taskctl ready --json
taskctl explain V587-001
```

`partial` records reviewed progress with remaining gaps. Only `completed`
satisfies a dependency. Do not start partial, deferred or archived work without
the user's decision. Leave `context.decision_needed` pending until resolved.
Record the decision and remove the open question before claiming. Check the
authorized scope even if a task is ready. Owners missing on existing active
tasks are unknown. Coordinate with the owner before recording `assignee` in YAML.

The queue reports existing plans that need coverage corrections before claiming.
Git reservations coordinate linked worktrees. Older, disconnected release histories
retain their ID reservations. Their unchanged task states do not override the
current baseline. Uncommitted work and explicit Git reservations still count.

## Write and finish

1. Fill a copy of `tasks/templates/feature.yml`, `defect.yml` or `chore.yml`
   outside the tracker. Use a declared epic and milestone. If a new milestone
   needs the new ID as its exit task, propose a specific unused ID in both files
   before validation. Keep one task per change as required by project policy.
2. Run `taskctl new --from-file /tmp/filled-task.yml`. Leave `id:` empty for
   allocation. By default Taskline takes the highest numeric V series across
   linked worktrees, then the next three-digit slot. Use `--prefix V588` for a
   new series. Existing letter suffixes occupy their base slot. A title generates
   the filename slug. The short form also needs `--milestone`.
3. Use the [claim and checkpoint commands](commands.md) with a stable agent.
   Creating or claiming sets `taskline: true` and enables structured acceptance,
   test coverage, ownership, progress and completion checks. Preserve native
   historical content. Do not assign other agents' work or fabricate evidence.
4. Run only the authorized targeted checks. Use `verify` and `complete` with
   the full implementation commit and observed results. Verify the commit in
   Git at delivery. Retain the full recorded hash when a later release replaces
   history. Defects require observations before and after the fix.
5. The CLI moves finished files into `tasks/done/` and regenerates
   `tasks/BACKLOG.md`. Update any direct links, run `make tasks-check`,
   review the staged rename and commit the completion record. After manual
   changes run `make tasks-backlog`. Follow local merge rules.
