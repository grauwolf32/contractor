# V572-003: deciding whether to reuse expanded workspace sources

[V572-003](../../tasks/v572-003-workspace-source-reuse.yml) remains pending until
[V572-002](../../tasks/v572-002-capacity-baseline.yml) measures the cost of fresh
extraction and the owner decides whether to change that guarantee. This note
does not enable an expanded-source cache or change production behavior.
[RTA-R119](../spec/execution/runtime-agent.md) and
[WSP-R40/R71](../spec/tools/workspace.md) still require fresh extraction.

## Measure before deciding

- Use local overlay workspaces with the same fixture sizes, target layout,
  offered load, slot count, and Prepare deadline. Compare repeated and distinct
  ZIPs. Separate cold runs from runs with a warm **encoded** archive cache:
  a warm hit saves the download but still performs fresh extraction.
- Count metadata lookups, downloaded bytes, and verified expansions. Separate
  extraction CPU and elapsed time from total Prepare time and queue wait.
  Record median and tail latency with sample counts, peak memory (RSS and PSS
  where available), and resource use after draining the workload.
- Consider a change only if warm-cache extraction is still a material bottleneck.
  Before changing the guarantee, agree on the minimum Prepare improvement,
  acceptable distinct-input and control RPC regressions, and maximum retained
  and in-flight memory. If the results do not meet those limits, keep fresh
  extraction.

## Candidate and acceptance evidence if approved

Start with a bounded, process-local immutable lower tree for **local overlay
only**. Key it by the trust domain, ordered authorized content keys, target
paths, extraction policy, and effective limits. Authorize every exact input
through current allocation metadata even on hits. Reattach the consuming
Artifact reference and ZIP member per allocation; identical bytes do not grant
access or transfer provenance.

Only complete validated expansions may be reused. State imports, materials,
edits, checkpoints, exports, and rollback stay allocation-private. Never share
a writable inode or expose a cache root. Bound resident and in-flight bytes,
entries, and waiters. Bypass reuse under pressure within the same Prepare
deadline. Roll back to fresh extraction if gains do not meet the agreed
thresholds or any isolation, accounting, or authorization check fails.

Show that four slots can serve 100 authorized same-key allocations with one
expansion when the entry fits without eviction. Compare exact provenance and
exported bytes against fresh extraction; verify independent edits and rollback
and that a later allocation still sees the original. Cover revoked or missing
sources, changed targets, malformed ZIPs, cancellation, timeout, expiry, and
capacity pressure. Direct, memory, and zero-ZIP paths must stay unchanged.
