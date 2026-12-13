---
name: openapi-documents
description: Reconcile a source-based API contract with the supplied implementation in small batches.
---

# Documenting implemented operations

Organize the work by registration module and mounted base. Distinguish inbound
registrations from outgoing client calls, mocks, generated client methods and example
requests. Follow nested prefixes, method-qualified patterns, route groups, mounts,
aliases and versioned routers. Count method and path pairs. Check for additional
methods on an already documented path. Keep a separate list of dynamic paths whose
effective names the code does not establish. Describe how to resolve them.

Use check_openapi_coverage to prioritize gaps. The static subset covers direct
application decorators and common Go registrations. Check other languages, routing
helpers and configuration separately. Work from source rather than guessing a missing
base. Do not turn a wildcard or a logical RPC method into an invented REST operation.

Trace each operation from parameter parsing through response serialization. Keep
path variables required. Separate a required body from its required properties.
For each success and explicit error response, distinguish guaranteed serialized
keys from nullable, conditional or omitted keys. Inspect the resolved schema for
each status, including a shared schema referenced by several handlers. Preserve
distinct read and write response types. Do not infer the database column type from
a path parameter. Check framework error shapes against the selected dependency.
If unknown, state the uncertainty. Never invent example payloads or hosts.

In OpenAPI 3.0 Schema Objects use singular example. An examples map in a Media
Type Object has different semantics. Never recursively rewrite examples everywhere.
Use relative current-origin server dot only when the base URL is unknown. Declare
tags before use. Lists replace prior values in a merge, so send the full required
list. Never remove a supported operation to suppress a diagnostic.
