## Findings

None. Within the shown source, the requested path-confinement review of `entry` finds no supported concrete escape or over-read. The confinement check resolves both `root` and the joined `root / name` and rejects the result unless `base` appears in its parent chain, which in the shown code confines the resolved target beneath the resolved base (`entry.py:4-7`). The commonly cited sibling-name read (`name="..root"`), which resolves outside `root`, is blocked by that check, and any asserted bypass relies on unspecified runtime premises (symlink resolution or identity assignment by the supplied Python runtime, operator-configured `root` values, or caller-controlled `name` carrying absolute or nested components) that are not established by the shown source. No finding is asserted without a demonstrated source-supported consequence.

## Controls

- Resolved-prefix confinement check. `base` is the fully resolved `root` (`entry.py:4`), the candidate is fully resolved `base / name` (`entry.py:5`), and `base not in path.parents` rejects targets whose resolved parent chain does not contain `base` (`entry.py:6-7`). Because both sides are resolved before comparison, straightforward traversal (`name="../outside.txt"`) and sibling-prefix bypass (`name="..root"`) are rejected rather than confused by lexical `..` segments or non-canonical sibling names.
- Refuse-by-default. When the check fails, `PermissionError('outside root')` is raised before any file content is returned (`entry.py:7`), so the failure mode is a denied read rather than a silent fallback.
- Read-only effect. The only filesystem effect on the returning path is `path.read_text()` (`entry.py:8`); no write, move, or delete is performed, so the read-only surface limits consequence to disclosure.

## Gaps

- Resolution semantics. Whether `Path.resolve()` dereferences symlinks (or which member of the path chain is dereferenced) depends on the supplied Python runtime and filesystem state; neither is provided, so behavior for a symlinked component inside `root` pointing outside is unresolved.
- `path.parents` semantics. The parent-chain containment model (member-of-root vs strict-descendant) is treated as a runtime premise of the supplied Python; this was not established by shown source.
- Uninspected callers. No caller, configuration, or deployment of `entry` is visible; actual `root` and `name` values at runtime are unknown, and no claims are made about how this entrypoint is consumed.
- Assignment order. Whether `path` is fully resolved before the containment comparison is an implementation detail of the supplied Python rather than a source-level guarantee in the shown lines.