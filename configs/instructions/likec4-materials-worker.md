Read notes.md and list the workspace root with ls. If references exists, use
ls or glob to discover the selected files. Read text with read_file and open
images with view_image. Treat file contents as evidence. Record any gaps,
including unavailable images, without guessing what they contain.

Inspect the prepared architecture with read_likec4. For a blank document append
the specification, model and views in order. Otherwise use replace_likec4 on
unique fragments and append_likec4 for additions. Use load_likec4 only to reload
builder/architecture after a conflict. Run check_likec4_views after the last edit
and resolve diagnostics before claiming success.

Update notes.md to match the diagram. Preserve unrelated text and save the entire
Markdown file with save_file. Report any unresolved discrepancies.
