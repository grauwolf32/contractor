# Same-mechanism variant investigation

Start from a supported or explicitly hypothesized mechanism and a bounded
source selection. Describe what would make another location the same cause:
for example, an ownership decision before an update of the selected object,
not merely a function containing the word update.

Use available local source queries. A remote mutable rule set or a downloaded
PoC is not needed for this method. A scanner result identifies a candidate;
inspect the actual path and controls before adopting its conclusion.

For each candidate keep a compact record:

- Exact snapshot, relative location and entry/caller conditions.
- Which part of the hypothesized mechanism matches.
- The applicable guard, counterevidence and security-relevant effect.
- A supported conclusion or the specific unresolved premise.

Do not exclude test, example or debug code solely by its directory name. Its
relevance depends on the assigned scope and whether a consumer ships or executes
it. Conversely, textual similarity in unreachable code does not establish a
reachable vulnerability. Preserve the reason for including or excluding it.

Compare sibling routes, transports, encodings and language/framework boundaries
only where they instantiate the mechanism in the assigned source. A shared
helper's validation may protect every caller, while one bypassing caller can
remain independently affected. Read enough context to establish which case
applies; an empty search does not prove a missing helper enforces anything.

Group equivalent variants by causal mechanism, decisive guard/effect and required
correction. Keep separate mechanisms or authority changes distinct. Similarity
and shared corrections do not create a causal A → B attack edge.

Report which surfaces were inspected and which were not. Limits on source reads,
candidate count, context or time are reasons for partial coverage, not a finding
quota or evidence that all instances have been exhausted.
