# Hypothesis-cycle follow-up callers

This opt-in overlay is excluded from the default catalog. The formal comparison
requires the retired profile in the [historical fixtures](../../../tests/internal/catalogtest/).
Its original version remains pinned for that comparison.

`eval-cycle-followup-smoke@1` selects the exact production generator/checker from
`hypothesis-source-cycle@3` with four-Task smoke limits. The formal Eval selects
`hypothesis-source-cycle@3` directly, preserving its twelve-Task budget.
`eval-cycle-result-review@1` reads one blinded evidence packet and publishes one
Markdown report using the configured Audit completion model at16384 response
tokens. It has only artifact-read and report-write tools. It cannot change Audit
or human-review records. See the [frozen protocol](../../../tests/eval/hypothesis_cycle_followup/README.md).
