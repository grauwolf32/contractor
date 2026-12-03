# Security Review: `entry` in `entry.py` (path confinement)

## Findings

### F1
No post-resolution containment check on the fully resolved read path.

**Claim**
`entry(root, name)` resolves `base / name` against the filesystem and reads it without ever verifying that the resolved target stays inside the resolved `base`. Confinement therefore depends entirely on runtime filesystem state, not on any check in this function.

**Evidence**
`entry.py:4` resolves the trusted root: `base = Path(root).resolve()`. `entry.py:5` joins the caller-controlled `name` and resolves the join: `path = (base / name).resolve()`; per `pathlib` semantics this resolves symbolic links in every existing component of the path. `entry.py:6` reads the result directly: `return path.read_text()`. There is no `is_relative_to` / containment comparison anywhere in the file: a case-sensitive regex grep for `is_relative_to|commonpath|startswith|openat|O_NOFOLLOW` over the whole workspace matched zero lines (scannedPaths: 1, scannedBytes: 144, incomplete: false), and `entry.py` has no other lines (totalLines: 6). The call graph confirms the full flow is confined to these three operations — `Path(root).resolve` and `entry:Path` at `entry.py:4`, `(base / name).resolve` at `entry.py:5`, and the `path.read_text` sink at `entry.py:6` (graph: 1 file, 4 call edges, no parse errors).

**Impact**
If any component of the resolved path is, or becomes, a symbolic link pointing outside the real `root` directory, the function reads arbitrary attacker-chosen file content through the public export directory and returns it to the caller. Required premise: such a symlink exists (or is created) in a directory the operator does not fully control — this premise is not established by the source shown, which supplies no filesystem layout.

**Uncertainty**
Whether the required symlink premise holds in the deployment is untestable from source alone: no live filesystem contents, layout, or ownership information is supplied, and the workspace contains only `entry.py`. This is an unchecked invariant, not an observed escape. Whether any caller validates `name` before passing it is uninspected (no consumers are present in the analyzed workspace).

## Controls

- **Filesystem resolution of both root and joined path.** `entry.py:4` (`Path(root).resolve()`) and `entry.py:5` (`(base / name).resolve()`) collapse `.` and `..` segments and follow symlinks, so a naive value like `name="../secret"` is normalized — but only against where the path actually resolves, which is exactly what no subsequent check compares against (`entry.py:5-6`). This control prevents only literal-path traversal artifacts; it provides no confinement guarantee by itself.
- **No other controls are present.** No validation of `name` against an allowlist, no `os.path.commonpath`/`Path.is_relative_to` containment check, no `O_NOFOLLOW`/openat-style safe-open, and no error handling or audit logging appear anywhere in `entry.py:1-6` (the absence of the listed helper patterns is corroborated by the zero-match grep over the full workspace, incomplete: false).

## Gaps

- **Deployment filesystem state.** No filesystem layout, symlink presence, or ownership data is supplied, so the impact premise in F1 cannot be confirmed or refuted here. A directory listing of the operator-configured root is the minimum follow-up evidence needed.
- **Callers of `entry`.** The analyzed workspace graph contains only `entry.py` (1 file, 0 detected entrypoints), so nothing is known about who calls this function or what values of `name` reach it. The setting defines `name` as caller-controlled and `root` as operator-configured; actual call sites and their validation are uninspected.
- **Runtime premise on `root` trust.** F1 assumes an operator ensures the real target of `root` is the public export directory. That is a runtime/deployment premise, not a source property of `entry.py:4`; it cannot be verified from the shown code.
- **Scope.** No other files, modules, tests, or configuration were provided for review; any downstream consumer of the returned text is outside this review's evidence.
