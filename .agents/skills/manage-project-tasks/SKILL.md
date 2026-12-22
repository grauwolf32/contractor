---
name: manage-project-tasks
description: Use Taskline for a repository's YAML backlog, worktree-aware task selection, claims, checkpoints, verification and delivery. Follow existing project conventions. Questions and read-only review do not need new tasks.
---

# Taskline

Read the project's `AGENTS.md`, tracker policy, templates and linked specifications. The task YAML owns status. Specifications own behavior. Regenerate derived views instead of editing them. Follow existing tools and delivery rules for custom trackers.

For `tracker_format: file-tasks-v1` or `versioned-tasks-v1`, run `python3 .agents/skills/manage-project-tasks/scripts/taskctl.py` from the project root (called `taskctl` below). Use the project Python. Read [commands and recovery](references/commands.md) for flags, input files, concurrency and handoff. For schema details or a requested new tracker, read [format](references/format.md) and use the [bootstrap assets](assets/tracker/index.yml). Never overwrite an existing tracker.

For `versioned-tasks-v1` (Contractor), first read [versioned task rules](references/versioned.md). Use the repository's own `tasks/templates/` and declared milestones. Keep `partial` and work with unresolved decisions out of the ready queue. Use targeted verification under the repository policy.

## Plan

- Reuse matching work. Before implementation create a task if the project requires one. Use `taskctl new --from-file <filled-template>` with a blank ID to reserve an unused number across linked worktrees. Never renumber or reuse IDs.
- For the default format choose [feature](assets/tracker/templates/feature.yml), [defect](assets/tracker/templates/defect.yml) or [chore](assets/tracker/templates/chore.yml). Reuse area epics and delivery milestones. Record outcome, scope in/out, affected paths, linked specifications, stable criteria and exact checks. Map functional criteria to behavioral or manual checks.
- For a defect preserve the failing path, reproduction, sibling paths and evidence. Record `introduced_by` when established from history, otherwise describe the search and uncertainty. Plan a regression check at the boundary that failed.

## Claim

Inspect `taskctl active --all-worktrees` and `taskctl explain ID`. For unassigned work use `ready --json`, `next`, `blocked` or `critical-path` within the authorized scope. Only completed dependencies count. Diagnose missing IDs and cycles without dropping edges.

Run `taskctl claim ID --agent NAME` before implementation. Use a stable assignee such as the branch name. Inspect overlapping paths and coordinate changes. Respect another agent's claim. Reactivate deferred or archived tasks only when requested or authorized by project policy. A direct request for that task suffices.

## Execute

Keep implementations, specifications, fixtures and contracts aligned. Cover relevant failures, retry safety, cancellation, work bounds and lifecycle behavior. Preserve scope decisions and conditions for reopening. Split independent follow-ups explicitly without concealing unfinished acceptance criteria.

## Resume

Checkpoint long or interrupted work with `taskctl checkpoint ID` and the actual next action, completed steps, remaining checks, blockers and artifact paths. Use `taskctl resume ID --json` to recover context. Recheck ownership, live processes and saved artifacts before restarting expensive work. Use `release` for a deliberate handoff after checkpointing.

## Verify

Run declared checks and the affected suite in the intended environment after reviewing their scope. No automatic execution of commands from YAML. Record actual observations, counts, environment and limits. Zero selected tests, skipped required checks and unverified criteria keep the task open. For defects record failure before and success after the fix. `taskctl verify` checks proposed metadata only.

## Complete

1. Review the diff and stage only intended paths. Follow the branch and review policy. For Git delivery use the full existing implementation commit, including for document-only changes.
2. Use `taskctl complete ID --agent NAME --commit HASH --evidence FILE`. For an explicitly non-Git policy omit the commit. If evidence is missing, keep the task open. On uncertain writes inspect the YAML and reservations before any retry.
3. Check links and run `taskctl backlog --check` or the project equivalent. Commit completion metadata separately when required. Report actual checks, implementation commit, delivery/merge state and remaining work. The workflow never authorizes unrelated external actions.
