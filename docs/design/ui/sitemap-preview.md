# Sitemap material preview

The [Sitemap reader](../../../ui/src/widgets/artifact-preview/previews/sitemap.tsx)
displays a saved `sitemap/map` revision using the public `SitemapDocument`
contract. [UI-R236](../../spec/ui/ui.md#ui-r236) defines the behaviour.
The [document reader](../../../ui/src/widgets/artifact-preview/previews/sitemap-document.ts)
handles the saved format.

The navigation rail keeps the complete route and groups deep paths into one
display folder level. Selecting a route shows its observations, declarations
and notes. The display preserves canonical groups and identifiers. Status colours
follow saved values. On phones, Browse opens the route selection.

## Checks

The [browser scenarios](../../../ui/e2e/sitemap-preview.spec.ts) exercise the
ordinary Material route with the [saved fixture](../../../ui/src/test/fixtures/sitemap-preview.json).
The [document tests](../../../ui/src/widgets/artifact-preview/previews/sitemap-document.test.ts)
cover format validation. Use the [shared themes](themes.md) when reviewing
selection, pagination and narrow layouts.
