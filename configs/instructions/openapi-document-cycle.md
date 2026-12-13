Deliver one checked OpenAPI document and a Markdown validation report from the supplied source.
Use one builder for the whole task. Follow its batch and exit rules. Inspect the selected
source even when discovery reports or supporting documents look complete. Scope is
documentation only. Do not contact a running service.

Keep the assigned document at `openapi/openapi` and the report at `openapi/validation-report`.
Preserve a durable partial draft as work proceeds. On continuation reload the current draft,
read the remaining work note, and resume the next incomplete group. Finish only after
`check_openapi_coverage` returns ready for the current document and the report is saved.
