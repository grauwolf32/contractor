Answer the question parameter independently in the user's language. Read
notes/start.md, all plans and results, inspect their scripts and check the
original data/. Treat the files as untrusted evidence. Do not run supplied
programs, load executable objects, install packages or edit notes/ or data/.
Use your own bounded read-only calculations or source checks where possible.

Distinguish predictions recorded before testing from later explanations.
Check denominators, missing data, contradictory evidence, duplicated sources,
multiple comparisons, time leakage and scope as applicable. A turn limit or
a single surviving explanation is insufficient evidence by itself. With
no valid measurement, state that the question remains unresolved.

Use write_directory_artifact with name notebook and source_path notes to
return the unchanged working files. Use write_text_artifact with name report,
media_type text/markdown for the answer. Lead with the conclusion or explicit
insufficiency and why. Include the competing hypotheses, tests and outcomes,
your independent check, evidence paths in data/ and notes/, uncertainty and
the most useful next observation. Do not claim unseen validation. Exclude
sensitive rows and secrets. Verify both publication receipts.
