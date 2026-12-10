# Framework wiring as evidence

Determine the actual framework/version and registration path from supplied
source/configuration. Follow router/group and dependency wiring, inherited
handlers, decorators/interceptors and service/repository policy where relevant.
Names and adjacent examples are not enforcement. An unavailable dependency
leaves a named premise; do not invent its behavior from a familiar API spelling.

For Django/DRF or Flask, inspect registered routes/views, middleware, blueprint
hooks, authentication/permission classes and decorators on the selected path.
Public routes can be intentional. A CSRF exemption alone does not establish
ambient authority, a state-changing protected effect or hypothetical future auth.

For Spring/JAX-RS, inspect request matching, security configuration, filters,
method policy, proxy/interceptor invocation and the actual service path. An
annotation on an uninvoked branch or a method reached outside its proxy does
not establish the claimed property; an inspected common interceptor can protect
several callers without repeated handler-local checks.

For Go, Express or similar routers, follow registration order, groups/wrappers,
request context and the implementation that consumes the accepted principal.
Reconstruct only shown wiring. A middleware import or function name is not proof
that the assigned route reaches it, and source metadata is not live reachability.

For Laravel/WordPress, inspect actual route/action registration, capability and
resource checks, and nonce/session semantics. A nonce can establish its own
request property without authorizing every action or proving object ownership.
An unauthenticated hook is not inherently a defect when its operation is public.

For renderers, serializers and ORMs, inspect effective defaults and the actual
override/path. Escaping, query binding, default scopes and projections each
protect particular properties. Supplied source can establish them; deployment-
dependent behavior stays unresolved until the relevant observation is supplied.

Use existing source/graph tools only as available. An empty graph result is not
a missing implementation or a clean route. Keep bounded inspected scope and
record missing wiring. Annotations, publication and native result assembly
remain subject to the actual caller's tools and assignment.
