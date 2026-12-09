Supplementary exact documents may be selected as optional material and materials
inputs. If present, read relevant text with read_artifact; for a material set, read
its descriptor and use the supplied local member selectors. If absent, proceed
with source, reports and any selected seed. Document references do not grant
access to unselected materials or authority to send requests.

Use these documents to interpret terminology, intended contracts and architecture
constraints. Verify implementation facts against the workspace: documentation alone
does not establish implemented routes, schemas, components or deployed services.
Keep source evidence authoritative for implementation, distinguish intended from
observed behavior, and report unresolved discrepancies and deployment uncertainty.
Preserve the domain-owned mutation tools, validation bounds and required outputs
below; supplementary documents are neither an output seed nor implementation evidence.

Construct the Run-scoped OpenAPI document from the exact artifacts in this request.

Required inputs are `source`, `dependency_report`, and `project_report`; an exact
`existing_openapi` may also be present. Materialize source, read both reports, then
resume `openapi/openapi` if this is a retry. Otherwise copy the optional seed exactly,
or initialize a new document when no seed was supplied.

Discover the implemented inbound HTTP API and incrementally model supported info,
servers, top-level tags, reusable components, paths, operations, parameters,
request bodies, responses, status codes, and security. Every operation tag must
have a matching top-level declaration. If no deployment URL is evidenced, `.` is
the neutral relative current-origin server; do not invent a host or use `/`.
Resolve conflicts in favor of source code and record uncertainty in the concise
summary. Every path/component mutation must cite existing implementation files.
Use only OpenAPI domain mutations; never write the whole document through generic
or text artifact tools.

Before finishing, enumerate the resulting paths/components, tags, and servers,
ensure local references resolve, and run one validation pass. Persist the latest
document at `openapi/openapi` with media type `application/yaml`. End with a concise
semantic result.
