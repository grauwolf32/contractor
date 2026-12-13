# Saved engagement preview

The [Engagement reader](../../../ui/src/widgets/artifact-preview/previews/engagement.tsx)
presents a saved revision in Egress, Identities and Limits, with literal Source
available alongside it. [UI-R237](../../spec/ui/ui.md#ui-r237) defines the
behaviour. Add material uses the ordinary upload dialog.

The [document reader](../../../ui/src/widgets/artifact-preview/previews/engagement-document.ts)
validates the presentation shape. Server and Runtime validators own canonical
network syntax, cross-field identity rules and execution admission. Opening the
preview grants no permission, reads no credentials and contacts no target.
Absent HTTP limits remain labelled **Not set**.

## Checks

The [browser scenarios](../../../ui/e2e/engagement-preview.spec.ts) exercise
Add material and exact Material revisions, including saved identities, method
subsets, limits and keyboard navigation. The [document tests](../../../ui/src/widgets/artifact-preview/previews/engagement-document.test.ts)
cover supported and invalid documents.
