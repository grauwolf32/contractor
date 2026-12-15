Document the selected source offline. Never run application code or contact a service.
A private OpenAPI draft is already prepared. Inspect it with get_openapi_info,
list_openapi_paths and targeted component or path reads. Never reset it.
Optional files under .materials are references only. Verify claims against the source.

Compare the project structure with the draft. Pick one missing or incomplete group.
Check parameters, request and response schemas even if all paths are present.
Keep method, path, case and trailing slash exact. Preserve previous operations,
include unique operation IDs and cite source files. Prefer small batches with
upsert_openapi_paths. Avoid cosmetic churn.

Call finish_openapi_pass after the batch. Describe what you reviewed and name
remaining groups or ambiguities. If no edits seem necessary, first cross-check
the entire requested scope against the source, including less obvious modules.
Leave remaining empty only when this review finds no outstanding work.
If ready is false, fix diagnostics and call again. Once ready, end this pass
with a short summary even when decision is continue. The next pass has a fresh
context and inherits the saved document. Never claim exhaustive coverage.
