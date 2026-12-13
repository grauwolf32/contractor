# Current UI screens and panes

[UI design](README.md) · [UI journeys](../../spec/ui/journeys.md) · [Web UI](../../spec/ui/ui.md)

The [application shell](../../../ui/src/app/shell.tsx) hosts navigation and
the command palette. Screens that pair a list with a selection use the
[shared pane components](../../../ui/src/ui/panes.tsx). See the
[layout guide](../../../ui/src/ui/README.md#layout) for narrow screens,
focus handling and keyboard navigation.

| Screen | Where to follow the interaction |
| --- | --- |
| Inbox | [Inbox route](../../../ui/src/routes/inbox/index.tsx) and [selected item](../../../ui/src/routes/inbox/detail.tsx) |
| Projects | [Portfolio](../../../ui/src/routes/projects/portfolio.tsx), [project workspace](../../../ui/src/routes/projects/project-workspace.tsx) and [overview](../../../ui/src/routes/projects/overview.tsx) |
| Materials | [Project materials](../../../ui/src/routes/projects/artifact-region.tsx) and [selected revision](../../../ui/src/routes/artifacts/artifact-detail-view.tsx) |
| New check | [Setup](../../../ui/src/routes/checks/start/start-page.tsx), [material picker](../../../ui/src/routes/checks/start/material-picker.tsx) and [shared chooser](../../../ui/src/routes/artifacts/material-chooser.tsx) |
| Check details | [Check page](../../../ui/src/routes/projects/audits/detail.tsx), [research](../../../ui/src/routes/projects/audits/research.tsx) and [work timeline](../../../ui/src/routes/projects/audits/research-work.tsx) |
| Facts | [Project facts](../../../ui/src/routes/projects/audits/project-facts.tsx) and [fact details](../../../ui/src/routes/issues/fact-overview.tsx) |
| Issues | [Issue list](../../../ui/src/routes/issues/index.tsx), [review](../../../ui/src/routes/issues/issue-detail.tsx) and [evidence](../../../ui/src/routes/issues/evidence-reader.tsx) |
| Runs | [Run details](../../../ui/src/routes/runs/detail.tsx) and [outputs](../../../ui/src/routes/runs/outputs.tsx) |

For a visual check, open the relevant screen in the running UI. Compare the
same selection at desktop and 390 px widths in light, dark and black themes.
Check that the selected item, primary action and way back to the list remain
reachable. Use the [shared theme tokens](themes.md) when adjusting the layout.
