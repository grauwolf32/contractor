# Comparison examples

These are synthetic methodological examples, not target findings or an oracle.

## A guard added in one route

The after snapshot adds an owner check before updating a selected object.
The before implementation and supplied policy show a lower-privileged caller
could previously update another owner's object. The source supports that narrow
delta. Inspect a related bulk-update route independently: a different middleware
or ownership-scoped query might protect it already. Neither the original defect
nor the guard's new name proves the bulk route's outcome.

## Cosmetic change

Both snapshots perform the same resource-scoped authorization before the same
effect; only a variable and formatting change. Report no demonstrated security
delta in the selected code. An advisory's description does not turn the rename
into a bypass or establish that a different component was fixed.

## Missing implementation

The after snapshot calls a new confinement helper, but its body and effective
dependency version are absent. Identify the intended property and missing helper
evidence. Do not claim that its presence proves confinement, or that its absence
from the supplied selection proves the helper has no protection.

## Runtime comparison unavailable

The same proposed reproducer runs on one fixture but the other fails to build.
That is not a successful differential test. Preserve the source-supported result
and the environment blocker separately. A failed test harness cannot establish
that the exploit fails against a successfully running fixed version.
