# Workflow, Audit and Agent editor ("studio")

[UI design](README.md)

A visualiser and editor for Workflow definitions, AuditProfiles with a live
Audit overlay, and Agent templates.

**Status (2026-10-07):** the first working **B node studio** is implemented at
`/catalog/studio`, linked from Library, definition details and each Check.
It uses V3B vocabulary and the light, dark and black [themes](themes.md).
Of three explored directions (a Catalog graph tab, a full-screen node studio,
matrix and flow views), the node studio was chosen on 2026-10-04.

## Implemented authoring and live view

- Import one authored Workflow, AuditProfile or AgentTemplate by file or paste.
  YAML comments, opaque fields, workspace settings and multiline values remain
  in the syntax tree. Aliases must be expanded before import to prevent one
  visual edit from also changing another anchored block. Imports are bounded
  to 1 MiB, 20,000 syntax entries and 256 blocks.
- A native canvas supports block drag/drop, pan, zoom, fit, keyboard movement,
  transition connections, artifact wires and a shared failure terminal.
  Layout stays separate from the authored YAML. Phones switch between Graph,
  Blocks, Properties and Console rather than squeezing all panes together.
  Dependency-based layout orders outcome branches and joins, Check type role
  dependencies and Agent components. Cycles and disconnected blocks remain
  visible, and cards have bounded heights to avoid overlaps. Auto arrange clears
  manual positions without changing YAML or undo history; Fit graph shows the
  complete diagram. Importing or replacing a draft opens its Graph pane.
- The inspector edits stage objectives, planners, sessions, agents, incoming
  files, results, output mappings and outcome/retry/escalation transitions;
  Check type inputs, role bindings, inventory, execution limits and review
  policies; and Agent model, instructions, sandbox, summarizer, tools and skills.
  Dedicated workspace forms cover direct/overlay sources, relative targets,
  state restoration and runtime-owned state/diff exports. Adding exports is one
  undo entry and creates compatible result slots when needed. Workflow execution
  defaults and stage overrides edit their native `spec.executionConfig` paths;
  unset fields inherit. Escalation edits inline selections and can explicitly
  clear an inherited credential. Tool-agent execution has typed argument bindings,
  result names and deadlines. Removing a nested setting keeps its parent selected.
  Advanced settings remain editable through block YAML and whole-document YAML.
  Renaming mapped blocks updates their explicit structural references.
- Agent template references, Check type Workflow references and Agent/summarizer
  model policies and LLM gateways can be chosen from
  the published catalog. Credential controls accept IDs, never credential values.
  The shared Dialog
  searches on the Server and reads 50 versions per page on demand. Selecting
  `name@version` edits only that reference and supports undo/redo; published
  projections never replace authored definitions. Manual references still work
  offline. Failed continuations keep loaded choices, searches reset cursors,
  duplicate versions are merged, and missing/repeated cursors stop continuation.
  A view is bounded to 20 pages; narrow the search for remaining versions.
- Problems, unapplied YAML and Diff since import have distinct states.
  Local Workflow checks cover YAML, form inputs, file paths, aliases and
  selector syntax. Graph edits check the entry stage, transition destinations,
  cycles and reachability, including retry and escalation continuations.
  An advisory warning flags a possible read before an authored producer.
  A project can already contain that file. Check types and Agent templates
  keep their own local checks.
- A clean graph can still fail Validate or Publish. The catalog checks Planner
  and Worker combinations, operation support, context management and execution
  settings. It also checks workspace eligibility, result bindings, media
  compatibility and required outputs across branches. For example, an optional
  source can work for a source reader. The catalog determines whether the
  selected tools permit it.
- For Operations users, **Validate** checks one applied Workflow against the
  installed catalog. A failed check links to the field when the resolver can
  locate it. Editing clears the result immediately. Use the CLI to check a
  complete bundle offline or to resolve other document kinds.
- Undo/redo is bounded in memory. Navigation, replacement and removal use the
  shared Dialog; reload warns about unsaved work. Drafts and imported YAML never
  go into localStorage or sessionStorage. Export can retain structurally incomplete
  drafts, with local errors visible, and applies pending syntactically valid YAML.
- Live mode reads the published definition at the Check's pinned digest and
  shows Check / Role / Review lanes, item states and acceptance, paginated reviews
  and the durable event stream. It fences a multi-request snapshot by Check
  revision and round, retains settled pages on errors and labels stale snapshots.
  If a historical Check's pinned profile differs from the catalog or cannot be
  loaded, its execution state remains visible with a separate definition warning;
  the current catalog roles are not attached to that historical execution.
  Item cells cover all loaded rounds and name their round; counts do not imply
  that an unloaded page was read. Design edits are kept separate from execution.
  Workflow drafts can be published through the ordinary managed publication API;
  AuditProfile and AgentTemplate remain local import/export drafts.

## Composition and rounds: proposed next direction

Keep the distinction established in [the Audit contract](../../spec/audits/audits.md):
Workflow defines one task's stages and local retry/escalation; AuditProfile
composes ordinary WorkflowRuns, and Audit holds process state and immutable
rounds. A later round represents new work after assessment, not another attempt
of an unchanged task.

The next Audit design should make preparation, worklist, role dependencies,
assessment, next-round decisions and stopping budgets visible together. Definition
and execution need separate views of the same process: configured policies in
Design, exact accepted rounds and their provenance in Live. This is a design
proposal; this Studio increment adds no new Audit contract or controller behavior.

Develop the existing source-to-OpenAPI-to-check composition first. The V62 task
files own readiness; round snapshots, retained cross-round dependencies and
proposal routing remain deferred under their stated reactivation conditions.
Once a second practical scenario, such as generation/validation/refinement,
demonstrates shared requirements, consider extracting a reusable composition
core while retaining Audit's check, evidence and review semantics.

## Scope decisions

- **Draft locally, export YAML.** The editor shows a graph and keeps a local
  draft in the browser. Operations users can check it through
  `POST /v1/workflows/validate` before publishing. `POST /v1/workflows`
  always performs its own definitive validation.
- **Audits: definition and live state.** Audits show both the AuditProfile
  definition and a live overlay of a running Audit.
- **Authored YAML is the source.** The public `WorkflowResource` is a lossy
  projection: it has no workspace section and returns resolved execution
  configuration. The editor therefore loads authored YAML, by file or paste.
  "Open from published" is possible only with a visible warning that the
  result is incomplete. Agent templates round-trip almost losslessly.
- **Validation follows the real rules:**
  - no cycles through `next`;
  - every Stage reachable from `entryStage`;
  - no Artifact read before a Stage writes it.
