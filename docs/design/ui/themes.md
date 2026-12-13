# Themes and typography

[UI design](README.md) · [Shared UI controls](../../../ui/src/ui/README.md) · [Web UI](../../spec/ui/ui.md)

[Theme preferences](../../../ui/src/app/theme.ts) default to System, which
follows the operating system's light or dark setting. Choosing Light, Dark or
Black explicitly fixes the palette. The root `data-theme` attribute always
contains the resolved palette. Light is the base CSS palette.

## Using the shared tokens

[theme.css](../../../ui/src/app/theme.css) owns the values for every palette.
Use its custom properties in route styles so a preference change updates
the whole screen. The [shared styles](../../../ui/src/ui/ui.css) show how
controls and panes use them.

| Purpose | Tokens |
| --- | --- |
| Page and panels | `--background`, `--surface`, `--surface-subtle`, `--line` |
| Text and secondary labels | `--text`, `--muted` |
| Primary action | `--primary`, `--on-primary` |
| Links, focus and selection | `--link`, `--focus`, `--sel-bar` |
| Status | `--success`, `--warning`, `--danger`, `--info` |
| Typography | `--font-sans` for text and controls, `--font-mono` for code, paths and key hints |

Both font stacks use system fonts. Routes inherit the shared typography.
Status indicators pair colour with an icon and a label. Aim for at least
4.5:1 contrast for text and 3:1 for progress segments and selection bars.
Check all three palettes on the [current screens](v3b-panes.md).
