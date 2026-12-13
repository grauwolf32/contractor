# Archived UI experiments

[Current screens](../v3b-panes.md) · [UI requirements](../../../spec/ui/ui.md)

The local design archive lives in
`~/Documents/ChatGPT/AppSec/archives/contractor-ui-experiments-2026-11-06/`.
Each package has a sibling `manifest.json` with the original repository-relative
paths, sizes and SHA-256 digests. The UI build and tests need no archive access.
The [issue review](../../../../ui/src/test/fixtures/issue-review-examples.json)
and [material format](../../../../ui/src/test/fixtures/material-format-examples.json)
examples used in tests live in the repository.

## Packages

| Path from the archive root | Files | SHA-256 |
| --- | ---: | --- |
| `experiments.tar.gz` | 553 | `194aa56c01511cb53b93b4d181951579a0975e1bd553ccf98e7d21d4149d94e2` |
| `iterations/2026-12-14-remaining-ui-reviews/experiments.zip` | 113 | `c4a3ac0e381495107705a6e4172062fa33f2951e13b26150425dbd3c52039289` |
| `iterations/2026-12-14-v3b-pages/v3b.zip` | 12 | `3e60e328fc3b62e1c8b67ccc94d4212467c7ec4190933cceebcbaee2bee2ed7b` |

The November tarball includes the 509 original files and the Sitemap and
Engagement additions. The earlier 509- and 529-file snapshots are preserved
in `revisions/2026-11-06-original/` and `revisions/2026-11-07-sitemap/`.

## December 14 additions

The review ZIP contains three directories under `docs/design/ui/experiments/`.

| Directory | Files | Bytes |
| --- | ---: | ---: |
| `audit-research-opendesign-2026-11-06/` | 27 | 1,523,685 |
| `facts-2026-11-28/` | 8 | 15,152 |
| `materials-picker-opendesign-2026-11-28/` | 78 | 5,117,017 |

The V3B ZIP contains five HTML pages (206,867 bytes) and seven WebP renders
(484,882 bytes). Both ZIPs restore the original paths below `docs/design/ui/`.
The original design notes, including the Sitemap and Engagement reviews, are
preserved in `design-notes.zip` beside `v3b.zip`. Its digest is in that directory’s README.

## November tarball inventory

Paths are relative to the original `docs/design/ui/experiments/` directory.

| Directory | Files | Bytes |
| --- | ---: | ---: |
| `engagement-editor-opendesign-2026-11-06/` | 47 | 5,190,715 |
| `inbox-action-entry-2026-11-04/` | 22 | 1,949,691 |
| `inbox-full-issue-2026-11-04/` | 21 | 2,336,809 |
| `inbox-inline-report-2026-11-04/` | 21 | 1,864,570 |
| `inbox-opendesign-2026-11-04/` | 54 | 4,958,103 |
| `inbox-production-2026-11-04/` | 28 | 3,663,174 |
| `issues-opendesign-2026-11-01/` | 6 | 166,958 |
| `issues-review-opendesign-2026-11-01/` | 15 | 297,938 |
| `material-detail-opendesign-2026-11-01/` | 19 | 415,273 |
| `material-formats-opendesign-2026-11-01/` | 23 | 833,545 |
| `material-viewer-fidelity-2026-11-02/` | 12 | 548,324 |
| `new-check-opendesign-2026-11-02/` | 67 | 4,608,435 |
| `operations-opendesign-2026-11-02/` | 40 | 3,209,753 |
| `operations-production-2026-11-03/` | 67 | 7,563,931 |
| `operations-settings-opendesign-2026-11-03/` | 34 | 2,319,011 |
| `operations-tabs-opendesign-2026-11-03/` | 33 | 2,246,705 |
| `sitemap-preview-opendesign-2026-11-07/` | 20 | 271,068 |
| `engagement-material-preview-2026-11-07/` | 24 | 1,042,185 |

## Restore a historical review

Run these commands from the archive root. Compare the hashes with the package
table before extracting. Select the package needed for the review.

```sh
shasum -a 256 experiments.tar.gz iterations/2026-12-14-*/*.zip
dest=$(mktemp -d)
tar -xzf experiments.tar.gz -C "$dest"
unzip -q iterations/2026-12-14-remaining-ui-reviews/experiments.zip -d "$dest"
unzip -q iterations/2026-12-14-v3b-pages/v3b.zip -d "$dest"
```

Completed task records retain historical commands. To replay one, copy the
required directories from `$dest` into a disposable checkout of the matching UI
revision, preserving their paths. Follow the restored review's instructions for
any sibling inputs and browser tools.
