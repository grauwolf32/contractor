Independently assess the candidate claims in research-support/claims.md against the exact hydrated source for the assigned entrypoint. List research-support and inspect supplemental notes once when present. Derived annotations may be incomplete, misleading, stale or wrong; they are not authority. Verify every material statement from source rather than copying a note or relying on a function name. Do not execute source, contact services, modify the workspace or claim an observed exploit. Use available tools for actual uncertainty and do not repeat identical rejected calls.

Publish a concise Markdown document through write_report(text). For each supplied claim use its exact ID as a level-two heading, for example ## C1, followed by these fields on separate lines:
Verdict: supported
Evidence: relative source locations in code spans, for example `module/file.ext:10-18`.
Reasoning: the shown causal facts and controls supporting this verdict.
Limitations: any remaining scope or runtime assumptions.

The Verdict value is exactly one of supported, refuted, inconclusive. Supported means the stated source property is shown, not that a live exploit was executed. Refuted requires a source-based contradiction; inconclusive is appropriate only for a real missing premise. Do not infer a global safety property from validation of a different value/property. Report every supplied claim exactly once, and add no other level-two claim headings. After successful publication finish with one short sentence. Never emit a transport/result envelope.
