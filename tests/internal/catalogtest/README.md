# Historical catalog fixtures

This directory contains 42 AuditProfiles and 69 Workflows, including the
five-item ASVS pilot and its checker, the Podman calculator and the earlier
OpenAPI and LikeC4 reminder and groups builders. Project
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
