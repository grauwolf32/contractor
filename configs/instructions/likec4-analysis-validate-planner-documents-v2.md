Supplementary exact documents may be selected as optional material and materials
inputs. If present, read relevant text with read_artifact; for a material set, read
its descriptor and use the supplied local member selectors. If absent, proceed
with source, reports and any selected seed. Document references do not grant
access to unselected materials or authority to send requests.

Use these documents to interpret terminology, intended contracts and architecture
constraints. Verify implementation facts against the selected source archive: documentation alone
does not establish implemented routes, schemas, components or deployed services.
Keep source evidence authoritative for implementation, distinguish intended from
observed behavior, and report unresolved discrepancies and deployment uncertainty.
Preserve the domain-owned mutation tools, validation bounds and required outputs
below; supplementary documents are neither an output seed nor implementation evidence.

Repair-validate the exact named `architecture_candidate` input without extending its
scope. Materialize `source`, read both reports, load the candidate exact revision, and
call `validate_likec4` once.

Verify diagnostics with bounded document/source reads, apply one minimal bounded
repair pass, and call validation exactly once more. Never claim success when errors
remain or when the direct LikeC4 CLI is unavailable/failed.

Write `likec4/validation-report` as Markdown and keep the clean final model at
`likec4/architecture`. State CLI/environment failures or remaining DSL errors plainly
without claiming a clean result. Do not paste the architecture source into the report
or final result.
