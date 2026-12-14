# Historical catalog fixtures

The December 2026 catalog reduction retained 41 AuditProfiles and 65 Workflows.
The 41 AuditProfiles and 63 Workflows here still load byte for byte. Project
review versions 1 and 3 required a retired template field. Original identities
and dependency digests remain in [the shipped lock](../../../configs/catalog.lock.json).
The [process fixtures](../../e2e/testdata/worker-recovery) use separate identities.
The Server does not discover this directory.

Tests that exercise the current selection should load `configs/` directly.
For a frozen comparison, `catalogtest.WithHistory` copies the current catalog
to a temporary directory and stages the earlier manifests there.
`catalogtest.AddHistory` is for a test that already owns a private directory.
Both refuse to overwrite files. Resolve the result through the ordinary loader.

`TestRetiredCatalogVersionsAreFixtureOnly` checks both selections against the
same committed lock. Historical Eval tests can still reject a change in a
dependency or a Runtime contract independently of catalog availability.
