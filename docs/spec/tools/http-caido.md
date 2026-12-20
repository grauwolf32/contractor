# HTTP and Caido tools

Requirement prefix: `HTP` · [Specification index](../README.md)

## Purpose and scope

This document owns the Runtime tool contracts used for HTTP exploration and
Caido-assisted security workflows:

- the generic HTTP Toolset `http-tools@1`: its operations, request contract,
  retries, response records, finding-selected exchange artifacts, allocation session state,
  request IDs and outgoing exchange store;
- how `http-tools@1` uses the `tool-http` route of the optional `http-proxy@1`
  adapter, and how the Runtime target policy applies on that forward-proxy
  route;
- how the HTTP tools apply a resolved Project HTTP target and its authorization
  at Runtime;
- the Caido Toolset `caido@1`: its static GraphQL operations, bounds,
  compatibility boundary, credential scrubbing and request tags;
- the `caido-graphql@1` Runtime adapter, its private handle and the endpoint
  and request-timeout rules of `worker.caido`;
- the checked-in templates `caido_analyst@1` and `http_explorer@1`;
- controlled engagement preflight with isolated identities and supplied credentials
  or cookies; its action journal is owned by [Audit execution](../audits/execution.md);
- allocation lifecycle, authority, metrics and stable error codes of both
  Toolsets.

The implementation is domain-specific, but the architectural boundary is the
same as for every Worker Toolset.

Interactsh callback registration, polling and its evidence contract are owned by
[Interactsh tools](interactsh.md). These callbacks do not upgrade HTTP/Caido
evidence to machine proof.

It leaves to other documents:

- the common Toolset boundary between AgentTemplate tool selection, Runtime
  label infrastructure configuration, private AllocationSpec settings and
  allocation-scoped Runtime adapters, and the rule that no label or Skill adds
  a tool the AgentTemplate omitted: [Toolsets](toolsets.md);
- the exact allowlist rule of AgentTemplate Toolset selection:
  [AgentTemplates](../configuration/agent-templates.md);
- the `worker.caido` RuntimeConfig field (its atomic shape, allowed members,
  publication and display, its `caido-bearer@1` credential and a complete
  example), the `http-proxy@1` adapter and its route targets:
  [Runtime configuration](../configuration/runtime-config.md);
- the Runtime target policy shared with scanners (host syntax, destination
  classes, allowed target networks, the denial codes and the DNS boundary of
  the direct client): [Security](../platform/security.md);
- the finding evidence snapshot of a selected HTTP request and its limits:
  [Findings](../findings/findings.md);
- how scanner Workers and scan planning apply the target policy, including
  `scan_target_denied`, `scan_target_unresolved` and `scan_proxy_unsupported`
  refusals: [Scanners](scanners.md);
- Skill metadata semantics, including that guidance never installs Toolsets:
  [Skills](skills.md);
- the Project HTTP target and its credential:
  [Projects](../artifacts/projects.md);
- the table of reserved artifact name prefixes and the generic payload limit:
  [Artifact store](../artifacts/artifact-store.md);
- the registry of error codes: [Errors](../platform/errors.md).

## Concepts

Terms are collected in the [glossary](../glossary.md); this document owns the
following ones.

- **HTTP Toolset (`http-tools@1`).** The Toolset that sends model-described
  HTTP requests to application targets and keeps an allocation-scoped HTTP
  session.
- **Caido Toolset (`caido@1`).** The Toolset whose model-visible tools call the
  trusted Caido control GraphQL API through static operations.
- **Caido GraphQL adapter (`caido-graphql@1`).** The typed private Runtime
  adapter that creates the allocation's Caido GraphQL client; it is not an HTTP
  forward proxy.
- **Caido client handle (`caido-graphql-client`).** The one private
  infrastructure handle that `caido-graphql@1` advertises and every `caido@1`
  tool requires.
- **Direct transport.** The Runtime-owned HTTP transport that `http-tools@1`
  uses when no `tool-http` route is resolved.
- **HTTP session.** The target cookie jar, allocation-memory default headers,
  authentication and history of `http-tools@1`.
- **Redacted session view.** The model-visible projection of the HTTP session
  that `http_session_get` returns.
- **Response record.** The bounded metadata and preview that `http_request`
  returns for one completed request.
- **Selected HTTP exchange artifact.** The immutable Run evidence artifact of
  media type `application/vnd.contractor.http-exchange+json`, published only
  after explicit selection by a result or Finding, containing its captured
  request and optional response.
- **Outgoing exchange store.** The allocation memory store of the latest
  outgoing exchanges from which a finding snapshots selected HTTP evidence.
- **Request ID.** The allocation-monotonic identifier of one `http_request`
  call.
- **Request tag.** The opaque allocation-derived `X-Request-Id` value that lets
  proxy history correlate HTTP tool and Caido Replay traffic.
- **Static operation.** A GraphQL document that is a source-code constant
  selected by a Caido tool method.
- **Caido capture.** Scrubbed raw request and optional response bytes in the
  allocation buffer; a finding can select this capture as HTTP evidence.
- **Runtime credential marker.** `[runtime-target-credential]` or
  `[runtime-credential]`, the text that replaces a header line carrying a
  credential the Runtime injected.
- **Active workflow.** A Caido workflow that `caido_workflow_run` starts
  asynchronously for a stored `request_id`.
- **Convert workflow.** A Caido workflow that `caido_workflow_run` runs on
  non-empty UTF-8 `input`.

## Model

### Two distinct facilities

`http-tools@1` sends model-described requests to application targets, either
through the `tool-http` forward-proxy route or directly. `caido@1` drives the
Caido control GraphQL API through the `caido-graphql@1` adapter. Both buffer inspected exchanges in allocation memory. A result or Finding explicitly selects
which exchanges become durable evidence; large convert workflow output remains
an artifact under its separate contract.

```mermaid
flowchart LR
    M[Model] -->|http_request| HT["http-tools@1"]
    HT -->|"tool-http route resolved (mandatory)"| P["http-proxy@1 forward proxy<br/>(for example Caido)"]
    HT -->|"no tool-http route"| D[Runtime-owned direct transport]
    P --> T[Application target]
    D --> T
    M -->|"caido_* tool: variables only"| CT["caido@1"]
    CT -->|"execute(static operation, variables)"| A["caido-graphql@1<br/>handle caido-graphql-client"]
    A -->|"endpoint + /graphql"| C[Caido control GraphQL API]
    HT --> B[Recent exchange buffer]
    CT --> B
    B -->|finding selection| F[Finding intake]
    F -->|atomic proposal and selected evidence| AS[(ArtifactStore)]
    CT -->|large convert output| AS
```

### HTTP session state

Each allocation of `http-tools@1` holds this state in memory:

| State | Holds | Model-visible as |
| --- | --- | --- |
| Cookies | The authoritative jar restored from the same Run/Namespace artifact | Cookie names and count |
| Default headers | Session default request headers | Non-sensitive values; redaction markers for sensitive headers |
| Authentication | `none`, `bearer` or `basic` | `auth_kind` |
| History | Recent request summaries and explicit failed outcomes | `http_history`; the history count |
| Outgoing exchange store | Shared bounded HTTP/Caido capture buffer, including attempts, available response bytes and invocation ownership | HTTP bodies through `http_read_body`; selection through HTTP entries in common `sources` for `evidence`, `finding` and `fact`; check-specific retention through `evidence` (AWC-R126) |
| Project target | Target URL, derived `Authorization` header and source secret | Never |

### One `http_request` call

```mermaid
sequenceDiagram
    participant M as Model
    participant H as http-tools@1
    participant R as tool-http proxy or direct transport
    participant T as Target
    M->>H: http_request(url, method, headers, query, body, body_type, timeout, follow_redirects)
    H->>H: Serialize with other calls, reserve a request ID, validate input
    loop Every attempt and redirect hop, within one call deadline
        H->>H: Clear transport cookies, add session state only on the original origin, check URL rules and target policy
        H->>R: Send (a resolved tool-http route is mandatory)
        R->>T: Request
        T-->>R: Response
        R-->>H: Status and headers, or transport failure
        H->>H: Reject a status outside 100..599 or a header block finding evidence cannot retain (http_response_invalid)
    end
    H->>H: Read the bounded body and retain the exchange in memory
    H->>H: Commit prospective cookies
    H-->>M: Response record with preview and request ID
```

### One Caido tool call

```mermaid
sequenceDiagram
    participant M as Model
    participant C as caido@1 tool
    participant A as caido-graphql@1
    participant G as Caido /graphql
    participant S as ArtifactStore
    M->>C: Tool call with variables only
    C->>C: Build bounded variables, unknown values fail before a request
    opt Replay, Automate or active workflow on a request
        C->>C: Check the allocation target policy before the first mutation
    end
    opt Replay or Automate
        C->>C: Put a fresh X-Request-Id tag into the exact request bytes
    end
    C->>A: execute(static operation, variables)
    A->>G: Request with injected bearer header, or as guest
    G-->>A: Response
    A-->>C: Exact operation-specific shape with matched identities, or a stable error code
    opt Request detail or completed Replay
        C->>C: Retain scrubbed exchange in the allocation buffer
    end
    opt Large convert workflow output
        C->>S: Scrubbed output under a reserved binding
    end
    C-->>M: Bounded result with previews and exact refs
    Note over C,G: No mutation is retried automatically
```

### Allocation lifecycle

```mermaid
flowchart TD
    PL["Placement of an allocation selecting caido@1"] -->|"effective labels resolve caido-graphql@1"| AG["Runtime Agent advertising the adapter"]
    PL -->|"adapter not resolved"| REJ["Rejected"]
    AG --> PR["Prepare, repeating the adapter check:<br/>adapter host, then selected Toolsets, then Worker"]
    PR -->|"caido@1 without its typed handle"| NC["caido_not_configured, no ready Worker"]
    PR --> ACT["Sequential A2A tasks share the allocation-memory HTTP session"]
    ACT -->|"finalize, release, abort or lease loss"| TD["Teardown<br/>close HTTP clients and Caido sessions<br/>erase local cookies, default headers and authentication<br/>clear the Project target URL, derived Authorization header and source secret<br/>overwrite or dereference secrets"]
    TD --> IDLE["Slot idle"]
```

## Requirements

### Scope and authority

**HTP-R1.** The controlled `http-target@1` adapter implements the
allocation-owned HTTP authority with explicit credentials in HTP-R137–146
and AUX-R104–106, including scanner execution through HTP-R148–149. It does not
upgrade the guarantees of `http-tools@1` or `caido@1` described here. Ordinary
HTTP/Caido tool behavior remains independently governed by this document.

**HTP-R2.** `http-tools@1` and `caido@1` use the same exact allowlist rule as
every other Toolset ([AgentTemplates](../configuration/agent-templates.md)).

**HTP-R3.** A Caido mutation is permitted only when its exact tool name is
selected.

**HTP-R4.** A Runtime label may configure HTTP routing or a Caido endpoint and
credential, but labels do not add either Toolset.

**HTP-R123.** A label can retarget the Caido client but cannot make `caido@1`
model-visible when the AgentTemplate omitted it.

That neither a Run label such as `debug` nor a Skill adds a tool the
AgentTemplate omitted, and that AgentTemplate selection is the model authority
boundary, is owned by [Toolsets](toolsets.md).

**HTP-R5.** Infrastructure endpoint and credential values never enter prompts
or tool arguments: the model never chooses an infrastructure endpoint, proxy
credential or Caido bearer token.

### Facilities and routing

**HTP-R6.** `http-tools@1` sends model-described HTTP requests to application
targets. It uses the `tool-http` route of the optional `http-proxy@1` adapter
(for example a Caido forward proxy) when that route is resolved, and a
Runtime-owned direct transport when no such route is resolved.

**HTP-R7.** A resolved `tool-http` proxy route is mandatory routing, not a
hint: its failure never falls back to the direct network (FAIL-HTP-1).

**HTP-R8.** `caido@1` calls the trusted Caido control GraphQL API. That
endpoint is not an HTTP forward proxy and must not be represented by
`httpProxy.proxyUrl`.

**HTP-R124.** `caido-graphql@1` is a typed Runtime adapter separate from the
`http-proxy@1` adapter, so the forward proxy and the Caido control API are
different typed configurations.

**HTP-R9.** The Caido GraphQL endpoint and credential are infrastructure and
therefore belong to one atomic `spec.worker.caido` RuntimeConfig field, whose
shape is owned by [Runtime configuration](../configuration/runtime-config.md).
`caido@1` requires the private `caido-graphql@1` adapter resolved for the
allocation.

### Caido endpoint

**HTP-R10.** The `worker.caido` `endpoint` is an absolute `http` or `https`
origin without userinfo, query or fragment; a deployment may include a fixed
path prefix in it. The Runtime appends exactly `/graphql`.

**HTP-R11.** HTTPS to the Caido endpoint uses system trust plus an optional
bounded PEM CA bundle (`caBundlePem`).

**HTP-R12.** `requestTimeoutSeconds` is 1..120 seconds (LIM-HTP-1) and defaults
to the allocation request timeout.

The optional `credential` member is specified by
[RCF-R109](../configuration/runtime-config.md), and a complete `worker.caido`
example is in [Runtime configuration](../configuration/runtime-config.md).

### Caido adapter

**HTP-R13.** `caido-graphql@1` advertises one private infrastructure handle,
`caido-graphql-client`. Every `caido@1` tool requires that channel.

**HTP-R14.** Placement must reject a selected Caido Toolset when the effective
labels do not resolve the `caido-graphql@1` adapter, and must choose a Runtime
Agent advertising the adapter. The Runtime repeats the check during prepare.

**HTP-R15.** The adapter uses `trust_env=false` and is not implicitly routed
through `http-proxy@1`.

Rationale: this avoids proxy loops.

**HTP-R16.** The adapter owns connection pooling, bounded request and response
reads, bearer header injection, the TLS context, safe metrics, and close and
credential erasure.

**HTP-R17.** The adapter exposes a narrow `execute(operation, variables)`
client in which `operation` is one implementation-defined static operation,
never arbitrary model GraphQL.

**HTP-R18.** Adapter capability discovery proves only that the local
implementation can construct the typed client; it deliberately does not contact
or introspect an infrastructure instance during Runtime Agent registration.

### HTTP Toolset operations

**HTP-R19.** `http-tools@1` exports these tools:

| Tool | Purpose |
| --- | --- |
| `http_request` | Send one bounded HTTP or HTTPS request and return metadata plus a small preview. |
| `http_read_body` | Read a bounded slice of a response body retained in allocation memory. |
| `http_history` | Return bounded allocation-session request summaries, oldest first. |
| `http_session_set` | Set persisted target cookies and allocation-memory headers and authentication. |
| `http_session_get` | Return the redacted session view. |
| `http_session_clear` | Erase cookies, headers, authentication, HTTP history and buffered HTTP exchanges; selected finding evidence remains immutable. |

**HTP-R20.** The callable shape remains compatible with the migrated Skills:
`http_request(url, method, headers, query, body, body_type, timeout, follow_redirects)`.

### Request contract

**HTP-R21.** `url` is an absolute `http` or `https` URL without userinfo. A
`#fragment` is client-side state and is removed before the request is sent.

**HTP-R22.** `method` is one of `GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS`.

**HTP-R23.** A request carries at most 64 bounded headers and query keys
(LIM-HTP-2).

**HTP-R24.** Session default headers plus request headers total at most 48 KiB
(LIM-HTP-3). The rest of the 64 KiB header block that finding evidence retains
(LIM-FND-8) is reserved for headers the Runtime adds: the request tag, `Host`,
the session `Authorization` and client defaults.

**HTP-R25.** A request whose complete header block, including session cookies
and authorization, would still exceed 64 KiB (LIM-FND-8) fails
`http_request_invalid` before it is sent, so every sent request can be selected
as evidence. The evidence limits themselves are owned by
[Findings](../findings/findings.md). Their shared byte ceilings are delivered
through CTL-R171 at startup. Ordinary and controlled HTTP use the same case-insensitive header replacement
and aggregate count/byte admission, including session updates and inferred
Content-Type. Runtime input-header admission uses the smaller
of its local input budget and the received header ceiling; body reads,
validation and derived decoded-string cache admission use the corresponding
received request/response ceiling. Provider GraphQL and Control Plane transport
bounds remain independent.

**HTP-R26.** Hop-by-hop headers, `Host`, `Content-Length`, proxy authentication
and CR/LF header injection are rejected.

**HTP-R27.** `body_type` is one of `none|json|form|text`, with at most 1 MiB of
encoded request body (LIM-HTP-5), tightened by allocation-local effective bounds.
The structured/exact representation contract is HTP-R160.

**HTP-R159.** `http_request` explicitly accepts native or once-serialized JSON
objects for `headers`, `query` and a `form` body, on ordinary direct/proxy and
controlled routes. Omitted/null headers and query remain optional; form requires
an object. Representation bytes use LIM-HTP-5; decoded values still satisfy the
tighter header/query/form rules. TLS-R41 structural bounds apply before any
send or session mutation. Session auth/cookie tools, Caido raw replay and private
transport byte inputs do not opt in.

**HTP-R160.** `body_type=json` accepts only a native object/array or one strict
serialized JSON object/array. Tool-owned TLS-R41 validation precedes one JSON
serialization; nested keys, scalar types and strings are never repaired. Null,
scalar roots, duplicate keys, extra encoding layers and malformed documents
fail `http_request_invalid` before sending, with TLS-R42 field/type guidance.
`body_type=text` requires a valid UTF-8 string and sends exactly its encoded bytes
without parsing, quoting, trimming or normalization. JSON scalars/strings/null,
intentional malformed JSON, duplicate keys, whitespace and escapes use this text
mode with an explicit `Content-Type: application/json`. A supplied Content-Type
is preserved; otherwise text retains its ordinary default. `none` accepts only
omitted/null body; `form` retains HTP-R159's object and encoding rules.

Structured representation bytes and final encoded bytes both obey the effective
request-body ceiling. Bounded parsing and encoding join outside session locks.
Ordinary direct, mandatory proxy and controlled requests consume this shared
preparation. Capture records actual transmitted bytes under existing credential
redaction. Target status responses, method retry rules, possibly-sent failures,
authority, cookies and request/evidence identity are unchanged. No automatic
semantic correction/resend, binary interface or exact HTTP framing is implied.

**HTP-R28.** `timeout` is 1..120 seconds, capped by the allocation settings
(LIM-HTP-6); when it is omitted it is
`min(allocation request timeout, 120 seconds)`.

**HTP-R29.** The timeout is one deadline for the whole call: connecting,
sending and reading every redirect hop and retry, retry waits, and reading the
complete response body. The same value also bounds each individual network
operation. A later finding submission has the existing independent intake deadline.

**HTP-R30.** Expiry of the deadline fails with the retryable
`http_request_failed` (FAIL-HTP-1).

**HTP-R31.** `follow_redirects` follows at most 10 redirects (LIM-HTP-7). Every
hop is parsed, stripped of its fragment and checked against the target policy
again.

**HTP-R32.** Before each send, including redirects and retries, the Runtime
checks the final httpx-built URL against the finding-evidence URL rules. A URL
that grows past 8192 UTF-8 bytes after encoding (LIM-HTP-8), contains a
backslash or has an invalid percent escape fails `http_request_invalid` before
that hop is sent.

**HTP-R33.** Raw control characters and hosts outside the shared host syntax
rule of the [target policy](../platform/security.md) are also invalid input
(`http_request_invalid`); neither the direct nor the proxy route resolves,
forwards or retries them as transport failures. The same holds for input from
which no request can be sent: a port outside 0..65535, or a header value,
session bearer token or session cookie that is not an HTTP/1.1 field value as
the request serializer enforces it (ASCII only; no NUL, CR, LF, VT or FF; no
leading or trailing space or tab; a cookie's `name=value` pair is one value).
`http_session_set` rejects such a header, token or cookie before any mutation
(HTP-R35), so a stored session value never makes later requests invalid. The
Project target, proxy, Caido, Interactsh, telemetry and Gateway credentials
that Runtime injects are not such input: RuntimeSettings admits only credential
field values, a stricter form of this grammar ([RuntimeConfig](../configuration/runtime-config.md),
RCF-R114), so a configured token never makes a request invalid or fails it at
send time.

### HTTP session

**HTP-R34.**
`http_session_set(cookies, headers, auth, replace_cookies, replace_headers)`
applies sparse updates; `auth` is exactly one of `{"kind":"none"}`,
`{"kind":"bearer","token":"..."}` or
`{"kind":"basic","username":"...","password":"..."}`.

**HTP-R35.** Sparse header, cookie and auth updates are validated as one
prospective state before mutation.

**HTP-R36.** The redacted session view that `http_session_get` returns contains
only `auth_kind`, non-sensitive default-header values, redaction markers for
sensitive headers, cookie names and count, and the history count. Cookie values
are not included in session projections. Explicit authorized artifact reads
remain available. An HTTP response may additionally report `cookie_checkpoint`
with `state="unconfirmed"`, a safe error code and recovery instruction (HTP-R130).

**HTP-R37.** Target cookies persist as the ordinary `http-cookie-session`
Artifact binding in the allocation's Run and resolved Agent Namespace. A fresh
HTTP toolset restores this binding before readiness, including retry and
escalation in the same Namespace. No new table or credential store is involved;
ordinary authorized Artifact tools can read it. Headers, basic/bearer session
auth, injected Project authorization, infrastructure/proxy/Caido credentials,
HTTP history and captures remain allocation memory and are never included.
Release, abort and lease loss erase local copies; Run purge owns all persisted
revisions (LIFE-HTP-1).

**HTP-R38.** `http_session_clear` commits the empty cookie jar before claiming
success, then erases local cookies, headers, authentication,
history and buffered HTTP captures (LIFE-HTP-2). Caido captures have their own
session lifetime. Selected finding evidence remains immutable (LIFE-HTP-3).

### Cookie continuation

**HTP-R127.** The cookie payload is compact UTF-8 JSON with exactly
`schema_version` (integer `1`), `target_origin` (the resolved Project target's
canonical `[scheme, host, port]`, or null without a Project target), and
`cookies`. Each cookie has exactly the Python CookieJar attributes `version`,
`name`, `value`, `port`, `port_specified`, `domain`, `domain_specified`,
`domain_initial_dot`, `path`, `path_specified`, `secure`, `expires`, `discard`,
`comment`, `comment_url`, `rest` and `rfc2109`. Nullable values remain null;
`rest` retains HttpOnly/SameSite extensions. Cookie identity is domain/path/name,
ordered by that identity. Duplicate keys/identities, unknown members, coercions,
incompatible schema/origin, and invalid matching attributes fail permanently
with `http_cookie_state_invalid`. Runtime owns the format; Go Artifact readers
and writers transport opaque bytes without a second cookie parser. Media type
is `application/vnd.contractor.http-cookie-session+json`.

**HTP-R128.** A jar is bounded to 128 cookies and 65536 encoded UTF-8 bytes
including metadata (LIM-HTP-37). Restore reads the direct binding with this byte
cap and never scans other artifacts. Absence starts empty; corrupt or oversized
state prevents readiness. Expired cookies are removed from the live jar against
the owning session's injectable clock before request construction, session
projections, merges and count/encoded-byte validation; omitting them only from
serialized output is insufficient. Session cookies survive only within this
Run's retention. CookieJar attributes preserve domain/path/Secure matching on
both transports; host-only cookies never reach subdomains. Without a Project target, ordinary RFC cookie
scope applies; explicit unscoped `http_session_set` cookies keep their existing
scope. With a Project target, explicit cookies are scoped to that host.

**HTP-R129.** The existing HTTP session lock serializes changes and Artifact
CAS uses the restored revision. Canonical unchanged bytes create no revision.
Cookie deletion and explicit clear publish an updated/empty jar. A cancelled or
incomplete response cannot publish prospective cookies. Checkpoint work starts
only after the full response and its exchange are accepted. Cancellation at this
later boundary joins the bounded checkpoint before releasing ownership; a
completed checkpoint may already be durable. Allocation teardown never writes
cookies. The existing allocation write fence and Stage terminal barrier finish
old mutations before replacement restore; no new receipt or lease is added.

**HTP-R130.** A completed target request retains its actual status and body
when cookie checkpointing fails. Its response includes `cookie_checkpoint` with
`state="unconfirmed"`, a classified code, and an instruction to call
`http_session_get` without repeating the HTTP request. Further requests and
updates are blocked until that recovery succeeds. If the template did not select
`http_session_get`, the Worker reports the unconfirmed checkpoint and stops HTTP
requests; a fresh allocation restores only committed state. Recovery reconciles exact
bytes; it retries only the pending Artifact PUT under the same CAS when the
original revision is still current. A different newer revision raises permanent
`http_cookie_state_conflict` and discards the pending write; another explicit
`http_session_get` can adopt that authoritative state. No target request is
replayed. Invalid local response cookies recover the last durable state.

**HTP-R131.** A checkpoint uses the existing exact-document helper: at most
two PUTs with identical bytes/precondition and one exact-value reconciliation
read. A definite denial is permanent `http_cookie_write_denied`; a divergent
CAS is `http_cookie_state_conflict`; unresolved transient storage/timeout is
retryable `http_cookie_storage_unavailable`. Restore makes at most two reads.
Restore is inside preparation's remaining deadline; checkpoint's own deadline
is capped by the current HTTP deadline or, for session controls, the configured
request timeout. Cancelled operations join their bounded Artifact task before
cleanup (FAIL-HTP-8). Sparse session updates and clear claim durable success only
after confirmed writes. No secret payload is added to errors, prompts,
summaries or telemetry.

### Project target authorization

**HTP-R39.** At Runtime, the configured Project target authorization replaces a
model-supplied `Authorization` header only on that exact origin. It is not
injected on another port or subdomain and is removed before following a
cross-origin redirect.

**HTP-R40.** The Project target origin also unlocks the Runtime target policy
for exactly the addresses it resolves to at allocation start and its port, so a
loopback or link-local application target is reachable without widening access
to its host.

**HTP-R41.** Model-visible HTTP session inspection reports neither the target
nor its credential.

**HTP-R42.** Allocation cleanup clears the target URL, the derived
`Authorization` header and the source secret before slot reuse (LIFE-HTP-4).

### Redirects and cookies

**HTP-R43.** The httpx transport cookie jar is scratch state: allocation-owned
cookies are the authoritative copy, and transport cookies are cleared before
every hop, including redirects and retries on direct and proxied requests.

**HTP-R44.** Prospective response cookies become session state only after
the full request succeeds and its exchange is buffered. An error or cancellation before that acceptance boundary does not commit the
prospective cookie jar (FAIL-HTP-2); a later cancelled checkpoint follows the
joined mutation rule in HTP-R129.

**HTP-R45.** Each redirect hop is compared with the originally requested
origin. A hop on another origin receives no session cookies, no session
authorization and no sensitive request header (`Authorization`, `Cookie`, and
any name containing `api-key`, `auth-token` or `access-token`); a later hop
back on the original origin receives them again.

**HTP-R46.** Every response is closed, including when its redirect target is
malformed or forbidden.

**HTP-R134.** A target `Set-Cookie` whose `name=value` pair is not such a field
value (HTP-R33), for example a UTF-8 value, is ignored, and a cookie it would
have replaced is kept. Such a cookie could not be sent back, and storing it
would make every later request to its origin `http_request_invalid`. The
cookie document rejects such a cookie when it is written or restored
(`http_cookie_state_invalid`, HTP-R127).

### Target policy on the forward-proxy route

`http-tools@1` and request-bound `caido@1` actions apply the shared Runtime
target policy owned by [Security](../platform/security.md): its host syntax
rule, destination classes, allowed target networks, the denial codes
`http_target_denied` and `caido_target_denied`, and the DNS boundary of the
direct client. The rules below govern only the `tool-http` route.

**HTP-R47.** With a `tool-http` route, the forward proxy resolves target names;
the Runtime does not resolve them locally, because proxy-only names are valid
there. The Runtime still applies every literal-address, name and Runtime
endpoint check of the target policy before sending.

**HTP-R48.** The route handle has no host list of its own: every tool request
names the allocation's target policy, and the handle refuses a denied
destination before any network I/O.

**HTP-R49.** A same-host target on `localhost`, `127.0.0.1` or `::1` behind a
local proxy such as Caido is therefore reachable exactly when the policy allows
it, as the Project target's origin or inside an allowed target network, while
Runtime endpoints, including the proxy and Caido endpoints on their loopback
ports, and metadata stay refused. Loopback then means the proxy's host: allow
it only when the proxy runs beside the Runtime.

**HTP-R50.** DNS-based address policy for proxied names belongs to that proxy.
Deployments needing a closed network boundary beyond this policy enforce it at
the proxy, by restricting the Runtime's network namespace, or both.

**HTP-R51.** Both the direct and the proxied path use normal TLS certificate
and endpoint-name verification; neither supports an agent-selected
`verify=false`.

**HTP-R52.** The proxy endpoint itself is Control Plane configuration and
cannot be changed by a tool argument.

### Retries and response status

**HTP-R53.** Retries are bounded to idempotent methods by default and cover
transport failure plus `408`, `425`, `429`, `500`, `502`, `503` and `504`. A
non-idempotent request is not retried unless a future explicit idempotency
contract is added.

**HTP-R54.** At most two retries follow the first attempt (LIM-HTP-9). The
first retry waits 0.25 seconds and the second 0.5 seconds (LIM-HTP-10); a
target's `Retry-After` (delta seconds or HTTP date) of at most 5 seconds
(LIM-HTP-11) replaces a shorter wait.

**HTP-R55.** A longer `Retry-After`, or a wait that would leave the retry less
of the call deadline than the wait itself, ends retrying: the last response is
returned as data, or the transport failure as `http_request_failed`
(FAIL-HTP-1).

**HTP-R56.** The target's 4xx or 5xx response is a valid response record, not
an adapter failure: generic HTTP response status is data, while a transport or
routing failure is an error. This requires the proxy handle to expose the
response status rather than collapsing it into a transport failure.

**HTP-R57.** Only a `407` answering a forwarded plain-HTTP request is treated
as the proxy refusing the route, because it may come from either hop. For HTTPS
the proxy's refusal fails the `CONNECT` tunnel before any request is sent, so a
`407` response is the target's own record.

### Response record

**HTP-R58.** A response with a status outside 100..599 (LIM-HTP-12) or with
headers that the finding-evidence contract cannot retain, including a header
block over 64 KiB (LIM-FND-8), fails `http_response_invalid` before
`http_request` completes.

**HTP-R59.** A completed final response and every sent request remain
available without request-body truncation while retained in the bounded buffer.
Intermediate redirect or retry response bodies are not retained: their status
and headers are recorded with `complete: false`. A failed or interrupted final
response is explicit; it is never presented as complete.

**HTP-R60.** The response record contains the request ID and tag, method, final
URL, status, content type and length, safe response headers, body kind, at most
8192 characters of text preview (LIM-HTP-14), truncation and elapsed milliseconds.
It contains no body ArtifactRef: ordinary execution does not publish evidence.

**HTP-R61.** `Authorization`, cookies, `set-cookie` and proxy headers are
removed from returned headers and from retained metrics.

### Response bodies

**HTP-R62.** The complete final response body is streamed into allocation
memory with a 16 MiB hard limit (LIM-HTP-15). The limit applies separately to
bytes received and to the decoded body. A too-large or interrupted response
retains a truthful failed capture without a fabricated complete body.

**HTP-R63.** `gzip` and `deflate` content codings are decoded incrementally, so
each layer counts all output against its byte limit, including every member
of a gzip stream. A malformed or incomplete member fails the whole read.
Each deflate layer contains exactly one raw or zlib-wrapped stream. Any
trailing bytes fail the read, regardless of the transport chunk boundary.
A coding chain with any unsupported coding is stored as received. HEAD, 1xx,
204 and 304 responses have no body to decode, even when headers describe
a compressed representation. Bounded-reader clients advertise only these
supported codings by default; installing an optional provider codec does not
widen their decoding or default advertisement.

**HTP-R64.** Captured body bytes use canonical base64. `http_read_body`
decodes text for inspection and returns binary slices as base64.

**HTP-R65.** The selected exchange JSON, including base64 expansion and
Server-issued finding association, must fit the Artifact plane's 64 MiB
payload limit (LIM-ART-4). The raw final response body remains independently
capped at 16 MiB; the proposal keeps its separate document limit.

**HTP-R66.** `http_request` does not create a response-body artifact.
Only finding selection publishes the exchange, through the atomic finding
intake described in [Findings](../findings/findings.md). No separate save tool
or all-traffic archive is part of this contract.

**HTP-R67.** `http_read_body` accepts only a request ID created by that
allocation, never an arbitrary ArtifactRef.

**HTP-R68.** `http_read_body(request_id, offset, length)` returns at most 8192
text characters or binary bytes (LIM-HTP-16). Offsets are characters for UTF-8
text and bytes for binary bodies. The body reader reports `body_truncated`;
for a controlled response retained only up to its transport limit, `total` and
`eof` describe that retained prefix. History retains the transport truncation
flag independently of preview truncation. Such a private prefix remains
incomplete and acquires no trusted finding or Audit evidence authority.

**HTP-R69.** A missing, expired, invalid or incomplete buffered final body
fails with non-retryable `http_body_not_found` (FAIL-HTP-3). Reads use allocation
memory and do not call the Artifact API.

### History, request IDs and the outgoing exchange store

**HTP-R70.** History contains at most 128 summaries (LIM-HTP-17).
`http_history(limit)` returns retained records in request-ID order, oldest
first, without previews or body content. Failed sent attempts are included with
an explicit error; validation or target denial before any send creates no
exchange. Evicted captures disappear from history.

**HTP-R71.** HTTP and Caido share one allocation buffer of at most 128 recent
exchanges (LIM-HTP-18) and 64 MiB of serialized capture JSON (LIM-HTP-33).
Each record retains the actual request, available response, attempts and
invocation ownership. Either limit evicts the oldest capture deterministically.
Replacing the same source and request ID releases its previous bytes.

**HTP-R72.** HTTP and Caido tool selectors share one allocation-local positive
integer allocator. Local IDs are never reused for another request during the
allocation and remain bounded by the existing retained-request count
(LIM-HTP-19). History may expose an authorized stored-request locator before its
exchange is buffered. Finding selection accepts a retained allocation-local ID
without a separate model inspection call. Runtime reuses buffered bytes, or asks
the owning adapter to read that one stored exchange through its existing access
and read deadlines. Unknown, expired, wrong-source or unauthorized selections
fail before publication. HTTP-specific body readers and Audit observations keep
their existing source and invocation checks. Caido adapters resolve local
selectors to provider IDs; the normalized capture retains provider identity.
Session/workflow/scope IDs and provider query expressions keep their own meanings.
Buffer bytes and locator mappings never enter serialized Worker state.

**HTP-R73.** An HTTP entry in the common `sources` argument of `evidence`,
`finding` or `fact` selects
one retained allocation-local exchange without sending or replaying target
traffic. An unavailable ID fails explicitly. A request with an absent or
incomplete response can be selected with its explicit outcome; selection does
not claim successful execution. Resolving a stored locator does not rewrite an
existing capture's invocation ownership, observation time or provenance.

**HTP-R74.** The selected exchange is an ordinary immutable evidence artifact
with a mandatory captured request and optional response, published and pinned
with its finding. Actual target headers and bodies are retained, including
model-supplied `Authorization` and `Cookie`; Runtime-injected Project credentials
use the existing marker. Caido capture keeps its existing scrubbing rules.
The format and publication boundary are owned by
[Findings](../findings/findings.md).

**HTP-R75.** Request IDs are monotonic for the allocation. Tool calls serialize
session mutation and request ID assignment; network waits do not permit a
second call to reuse state or an ID.

**HTP-R76.** Once reserved, a request ID is never reused after validation
failure, transport ambiguity, cancellation, evidence publication ambiguity,
session clear or close (FAIL-HTP-1, FAIL-FND-1).

**HTP-R77.** Allocation release joins in-flight capture work before erasing
the buffer. Captures that were not selected by a committed finding leave no
ordinary HTTP artifact. Cancellation racing with finding commit is reconciled
through the existing finding receipt (FAIL-FND-1).

### Caido Toolset operations

**HTP-R78.** `caido@1` retains these model-visible names:

| Tool | Static Caido operations |
| --- | --- |
| `caido_scope` | Page the scope catalog or create one bounded allow/deny scope |
| `caido_history` | Query paginated proxy history using bounded HTTPQL text |
| `caido_request_detail` | Read request/response metadata and bounded raw previews and finding-selectable capture |
| `caido_replay` | Replay a stored request or one bounded supplied raw request |
| `caido_automate_run` | Create, configure and start bounded Automate fuzzing |
| `caido_automate_results` | Page the result set of one Automate entry |
| `caido_sitemap` | Browse the root or descendants with bounded depth and result count |
| `caido_workflow_list` | Page the workflow catalog, optionally by known kind |
| `caido_workflow_run` | Run one convert or active workflow with bounded input |
| `caido_workflow_findings` | Page findings created by workflows |

**HTP-R79.** Every GraphQL document is a source-code constant selected by the
tool method; the model supplies variables only. Variable objects are strictly
built and bounded, and unknown sort, strategy, kind or depth values fail before
a request.

### Caido compatibility

**HTP-R80.** Caido compatibility is defined by GraphQL operation shape, not by
a claimed Caido semantic-version range. The Runtime performs no introspection,
arbitrary query fallback or startup schema negotiation.

**HTP-R81.** A configured Caido endpoint is compatible when it accepts the
checked-in operation documents, field selections, input and enumeration values
and exact response identities used by the selected tools.

**HTP-R82.** Missing or renamed fields, changed nullability, an unknown
response member or another schema drift becomes a bounded
`caido_response_invalid` or `caido_request_failed`, and arbitrary GraphQL or
server text is discarded. Drift does not trigger a less constrained query
(FAIL-HTP-4).

**HTP-R83.** A Caido upgrade is an explicit compatibility event: deterministic
fixtures for all static operations and the repository compatibility gate must
pass before the supported deployment is updated. A future version that needs a
different document receives a reviewed adapter or tool revision rather than
runtime-generated GraphQL.

**HTP-R84.** For Caido 0.56.2, filtered history supplies an `HTTPQLInput`
object with a `code` field.

**HTP-R85.** Caido 0.56.2's numeric `Timestamp` scalars contain integer
milliseconds since the Unix epoch; tools normalize them to UTC ISO 8601 strings
with millisecond precision. Bounded textual timestamps remain accepted for
compatible deployments. Boolean, fractional, negative and overflowing numeric
timestamps are malformed responses.

**HTP-R86.** A deployment compatibility check should exercise a real proxied
request through the production history and request detail tools.

Rationale: schema validation alone does not validate scalar values.

### Caido limits

**HTP-R87.** Caido tools apply these common limits:

| Resource | Limit | Registry |
| --- | ---: | --- |
| One GraphQL response, received and decoded | 16 MiB | LIM-HTP-19 |
| Raw request supplied to replay or a workflow | 1 MiB | LIM-HTP-20 |
| Inline raw preview | 8192 characters | LIM-HTP-21 |
| History, sitemap, scope, workflow, results or findings page | 100 entries | LIM-HTP-22 |
| Scope allowlist plus denylist | 256 terms | LIM-HTP-23 |
| HTTPQL or filter text | 8192 UTF-8 bytes | LIM-HTP-24 |
| Automate targets | 32 | LIM-HTP-25 |
| Automate payloads | 1000 and 1 MiB total | LIM-HTP-26 |
| One payload or target | 8192 UTF-8 bytes | LIM-HTP-27 |
| Automate workers | 1..50 | LIM-HTP-28 |
| Poll or wait | At most the allocation deadline and 60 seconds | LIM-HTP-29 |
| One GraphQL response structure | 100,000 JSON values, depth 32 | LIM-HTP-34 |
| One model-visible Caido tool result | 1 MiB of compact UTF-8 JSON | LIM-HTP-35 |
| Retained sitemap snapshot | One per allocation; 16 MiB of encoded entries plus at most 100,001 eight-byte offsets | LIM-HTP-36 |

**HTP-R126.** `caido_sitemap(parent_id="", scope_id="", depth="DIRECT",
cursor="", limit=100)` starts a root or descendant selection. `depth` is
`DIRECT` or `ALL`, and `limit` is an integer from 1 through 100. The result has
`entries`, `total_entries`, zero-based `offset` and `truncated`; a truncated
page also has `next_cursor`. A page may contain fewer than `limit` entries to
fit LIM-HTP-35. A valid collection exceeding one page is not malformed.

The provider's root and descendant queries return flat collections without
provider pagination. The first call fetches and strictly validates the entire
selected collection under LIM-HTP-19 and LIM-HTP-34, then retains one indexed
snapshot under LIM-HTP-36. Following calls pass `cursor=next_cursor` and may
choose a new `limit`, but must omit `parent_id`, `scope_id` and `depth`.
Pages preserve the snapshot's provider order even if Caido changes. Replaying
a cursor returns the same entries for the same limit without another provider
request. Starting or refreshing a selection invalidates the previous snapshot
and its cursors, including when the new request fails. Cursors from another
allocation or an invalidated snapshot fail `caido_request_invalid`.

Provider JSON decoding and snapshot construction run outside the event loop;
each is bounded by the complete response limits. Continuations use indexed
offsets and decode at most one page, with no whole-collection rescan. Cancelled
or expired calls join their processing before releasing the session lock;
they do not publish a new snapshot. Finalize or release erases the snapshot.
Malformed nodes anywhere in the selected collection fail
`caido_response_invalid`; a response exceeding the byte bound fails
`caido_response_too_large`. The caller may narrow `parent_id` or `scope_id`
when a complete provider selection exceeds the source bounds. Failures retain
the redaction rules of HTP-R112.

**HTP-R147.** `caido_scope(action="list", limit=100, offset=0)` and
`caido_workflow_list(kind="", limit=100, offset=0)` page the scope and
workflow catalogs. `limit` is an integer from 1 through 100 (LIM-HTP-22) and
`offset` a zero-based integer. The result has `scopes` or `workflows`,
`total_scopes` or `total_workflows`, `offset` and `truncated`; a truncated
page also has `next_offset`, and calling again with `offset=next_offset` and
the same `kind` reaches every selected member. A page may contain fewer than
`limit` members to fit LIM-HTP-35, and an offset at or past the end returns an
empty final page. A valid catalog exceeding one page is not malformed.
`caido_scope(action="create")` keeps `limit` and `offset` at their defaults.

Caido returns these catalogs, like the entries of one Automate session, as
flat collections without provider pagination. Catalogs are expected to hold
tens of members; the maximum is what fits LIM-HTP-19 and LIM-HTP-34. Every
call reads the complete catalog, strictly validates every member, including
workflows the `kind` filter leaves out, and pages the selected members in
provider order. A malformed member anywhere fails `caido_response_invalid`; a
response exceeding the byte bound fails `caido_response_too_large`.
Validation and page assembly run outside the event loop, and a cancelled or
expired call joins them before releasing the session lock (HTP-R132). No
catalog state is retained between calls, so nothing needs refreshing or
erasing at release; each offset indexes the catalog as that call read it, and
a changed total shows that the catalog changed between pages.

`caido_automate_results` reads the complete entry list of its session the
same way and selects the explicit `entry_id` or, when it is empty, the last
listed entry, which is the newest. An `entry_id` that is not among the
session's entries is `not_found`, and a session without entries is
`no_entries`. The returned session and entry identities must equal the
selected ones (HTP-R110).

Rationale: these catalogs are small and rarely change, so re-reading them per
page keeps no per-allocation state. A retained snapshot like the sitemap's
(HTP-R126) becomes appropriate if a deployment shows catalogs whose re-read
per page is costly or whose order changes while it is paged.

### Raw exchanges and workflow output

**HTP-R88.** Request detail and completed Replay retain scrubbed raw exchanges
in the shared allocation buffer and return bounded previews and source IDs.
They do not publish ordinary exchange artifacts. Large workflow output remains
under the existing allocation Artifact client contract (HTP-R93).

**HTP-R89.** Request detail validates and decodes both available Caido Blobs
before buffering one exchange (FAIL-HTP-5). The request is mandatory; a response
may be absent. The same adapter read also resolves a history-only local ID for
Finding attachment. A buffered exchange is reused without another GraphQL read
or replay, including across logical invocations in the same allocation.

**HTP-R90.** Caido capture preserves scrubbed raw request and response bytes
using canonical base64. Each returned preview is at most 8192 characters
(LIM-HTP-21), or 6144 binary bytes encoded as base64 (LIM-HTP-30).

**HTP-R91.** A missing request or session is an explicit bounded `not_found`
domain result. A malformed partial GraphQL result is `caido_response_invalid`
and replaces no buffered capture (FAIL-HTP-5). A valid request with no response
is retained with `response_unavailable`; missing capture alone does not prove
a target transport failure.

**HTP-R92.** `caido_workflow_run` dispatches by mutually exclusive input:
`request_id` starts an active workflow asynchronously, while non-empty UTF-8
`input` runs a convert workflow.

**HTP-R93.** A convert result is returned inline only when it is bounded UTF-8;
a large text or any binary result is written to one exact reserved
`caido.output.*` artifact with a bounded preview in the tool result.

**HTP-R132.** Payload processing of a Caido tool call runs outside the event
loop, in a worker thread that the call joins: decoding and canonical
validation of request, response, convert-output and Automate payload Blobs,
scrubbing (HTP-R94, HTP-R95), raw previews, convert-output decoding, and the
Replay and Automate request tag and placeholder offsets (HTP-R98, HTP-R104).
Each step is bounded by the complete response limits (LIM-HTP-19, LIM-HTP-34)
and the raw request bound (LIM-HTP-20). The session lock is held across each
step. A cancelled or expired call joins its running step before the lock is
released, and then buffers no capture, writes no artifact and sends no further
GraphQL request. Structural validation of at most one page of nodes and the
redaction of a result within LIM-HTP-35 stay on the event loop.

### Credentials in Caido-captured traffic

**HTP-R94.** Caido stores proxied traffic as sent: when the `tool-http`,
`tool-subprocess` or `llm-gateway` route uses Caido as its forward proxy, those
requests carry the `Authorization` and `Proxy-Authorization` values the Runtime
injected. Request detail and Replay previews, exchange artifacts and convert
output therefore replace a header line whose value equals the Project target
credential with `[runtime-target-credential]`, and one whose value equals the
proxy or Gateway credential with `[runtime-credential]`, at any length; the
authentication scheme compares case-insensitively.

**HTP-R95.** Other Runtime secrets, and these header values elsewhere in a
message such as an echoing response body, are replaced by `[REDACTED]` in raw
bytes and in every result string when they are at least 16 bytes long
(LIM-OBS-3), under the shared substring policy
([OBS-R31](../platform/observability.md)).

**HTP-R96.** Previews, sizes and artifacts describe the scrubbed bytes, while a
captured request used for Replay or Automate is still submitted to Caido
unchanged.

**HTP-R97.** Caido itself retains the credentials and evaluates HTTPQL filters
against them (LIFE-HTP-6), so a deployment that must keep the Project
credential from the model does not route credentialed traffic through Caido.

### Request tags

**HTP-R98.** Replay requests receive an opaque allocation-derived
`X-Request-Id` tag. HTTP tool and Caido Replay counters use distinct infixes,
so proxy history can correlate traffic without exposing Run or Stage IDs. Tags
are safe observability identifiers, not authentication.

**HTP-R99.** Reserved HTTP and Caido request tags, like request IDs, are
monotonic and are never reused after an ambiguous or cancelled operation.

### Scope, Replay and Automate

**HTP-R100.** `caido_scope(action="create")` requires a bounded non-empty name
and accepts at most 256 non-empty allow and deny terms in total (LIM-HTP-23).

**HTP-R101.** `caido_replay` accepts exactly one source: an existing request
ID, or a UTF-8 raw request plus host, port and TLS.

**HTP-R102.** Before the first mutation, `caido_replay` replaces any existing
`X-Request-Id` header in the exact request bytes and consumes a fresh tag. The
tag is not reused after cancellation or an ambiguous response loss
(FAIL-HTP-6).

**HTP-R103.** Replay polling may return only `completed`, `failed`, `timeout`,
`started`, `rejected` or `not_found`, as supported by the chosen path.
`timeout` describes only the bounded local observation window: it neither
claims that Caido stopped nor starts a cleanup mutation (FAIL-HTP-6).

**HTP-R104.** `caido_automate_run` reads one existing request, injects its own
fresh tag, then computes every placeholder against the exact tagged UTF-8 bytes
submitted to Caido. It rejects missing, duplicate or overlapping targets.

**HTP-R105.** One simple payload list may contain at most 1000 values and 1 MiB
in total (LIM-HTP-26); empty and control-character payload strings remain valid
fuzz inputs.

**HTP-R106.** The Automate strategy is exactly
`SEQUENTIAL|PARALLEL|MATRIX|ALL`, workers are 1..50 (LIM-HTP-28), delay is
0..60000 ms (LIM-HTP-31), redirects are disabled and Caido request retries are
configured to zero (LIM-HTP-32).

**HTP-R107.** Raw Replay connections, captured Replay and Automate connections,
and captured requests passed to active workflows must pass the allocation
target policy before their first mutation. A denied destination cannot be
revived by a Caido scope rule or by an allowed-target-network exception for a
Runtime service.

### Caido failures

**HTP-R108.** No Caido mutation is automatically retried. A transport error
after send has an unknown remote outcome and is returned as a non-retryable
bounded failure for that model-visible action (FAIL-HTP-6); the Worker may
inspect Caido state before deciding whether another explicit tool call is
appropriate.

**HTP-R109.** Read-only polling queries also use no transport retry
(FAIL-HTP-4).

**HTP-R110.** Every returned object has an exact operation-specific shape, and
identities returned for an ID-addressed query or mutation must match the
requested or session identity before they are exposed.

**HTP-R111.** Known Caido domain failures become bounded tool results. Every
user-error selection includes `__typename`, so a user-error type without its
own fragment (for example one added by a newer Caido) is still a `rejected`
result whose `error_code` is that type name rather than an invalid response.

**HTP-R112.** Transport, JSON, GraphQL and schema errors return a stable code
and retryability without echoing the endpoint, bearer token, raw query,
variables or arbitrary server text.

**HTP-R133.** Both Toolsets classify only documented failure families into
their error codes: their own errors, Artifact client errors, capture
validation, the `tool-http` route failure, and the transport family of an
httpx exchange: httpx errors and `OSError`, including the `ssl.SSLError` of a
corrupt TLS record that httpcore does not map. The Caido adapter, the
`tool-http` handle and both routes of `http_request` share that one definition
for sending and for reading a response, as does the Interactsh adapter
([Interactsh tools](interactsh.md)). Every failure inside
the route's transport, which the model Gateway shares, is a route failure;
building a request is not routing, so input that cannot form one is invalid
(HTP-R33) on both routes. Any other exception is an implementation failure. It
keeps its type, is never reported or retried as a transport failure, and
reaches the Worker's tool-error handling, which answers the model with the
non-retryable `tool_call_failed` that names only the tool and the exception
class ([OBS-R32](../platform/observability.md)). The Caido adapter still
records the failed operation. A Caido mutation that fails this way is not
retried and its request tag is not reused (HTP-R99, HTP-R108). An
`http_request` attempt that fails this way remains in history as an incomplete
exchange marked `transport_error` (HTP-R59), and its request ID is not reused.

### Allocation lifecycle

**HTP-R113.** Prepare order is adapter host first, selected Toolsets second,
Worker last.

**HTP-R114.** Creating `caido@1` without its typed handle fails
`caido_not_configured` and does not create a ready Worker (FAIL-HTP-7).

**HTP-R115.** HTTP direct and proxied clients and Caido sessions are closed on
finalize or release through their owning Toolset or adapter, and secrets are
overwritten or dereferenced before the slot becomes idle (LIFE-HTP-4).

**HTP-R125.** Allocation teardown erases all local session credentials and client
handles (LIFE-HTP-4).

### Checked-in templates and the Caido Skill

**HTP-R116.** The checked-in `caido_analyst@1` template is a closed assignment.
It selects all ten `caido@1` operations, the bounded `http_request`,
`http_read_body` and `http_history` operations, text artifact read and write,
and the versionless `skills/caido-stored-evidence` ref. The shipped
`security-analysis@6` uses `caido_analyst@3` in one passthrough Stage.

**HTP-R117.** `http_explorer@1` is the reusable HTTP-only template; it selects
all six `http-tools@1` operations without a Caido Skill or adapter requirement.

**HTP-R118.** The Workflow, these templates, their instructions and the Skill
contain no endpoint, proxy route or credential setting; a deployment binds
those separately through RuntimeConfig labels.

**HTP-R119.** The association between the Caido Skill and its template is
configuration, not Skill metadata semantics ([Skills](skills.md)). A repository
compatibility gate scans the model-visible operation names in the bundled Caido
package and requires them in the exact checked-in template; changing either
side requires a reviewed configuration or Skill revision and a new canonical
package digest.

### Metrics

**HTP-R120.** Metrics may retain the tool or operation name, outcome, duration,
status class, request and response byte counts, retry count and safe error
code. They must not retain URLs, query or filter text, headers, cookies,
credentials, raw bodies, payloads, findings or GraphQL data.

**HTP-R121.** The HTTP and Caido tools add no durable metrics plane: the
Toolset call counters and Runtime adapter metrics remain the only ones.

### Error codes

**HTP-R122.** The stable error codes of the two Toolsets include:

- `http_request_invalid`, `http_response_invalid`,
  `http_response_too_large`, `http_body_not_found`, `http_cookie_state_invalid`,
  `http_cookie_state_conflict`, `http_cookie_write_denied` (all non-retryable),
  `http_request_failed` and `http_cookie_storage_unavailable` (retryable,
  HTP-R30, HTP-R131), together with `http_dns_failed`, `http_tls_failed`,
  `http_connection_failed`, `http_timeout` (non-retryable controlled outcomes)
  and `http_target_denied`, which the
  [target policy](../platform/security.md) owns;
- `caido_not_configured`, `caido_request_invalid`, `caido_request_failed`,
  `caido_response_invalid` and `caido_response_too_large`.

## Interfaces

- Tool calls:
  `http_request(url, method, headers, query, body, body_type, timeout, follow_redirects)`
  (HTP-R20), `http_read_body(request_id, offset, length)` (HTP-R68),
  `http_history(limit)` (HTP-R70),
  `http_session_set(cookies, headers, auth, replace_cookies, replace_headers)`
  (HTP-R34), `http_session_get` and `http_session_clear` (HTP-R19); the ten
  Caido tools (HTP-R78).
- Finding evidence selection: HTTP entries in `finding(sources=...)` or
  `fact(sources=...)` (HTP-R73), specified in
  [Findings](../findings/findings.md).
- Adapter: `caido-graphql@1` with the private handle `caido-graphql-client` and
  the client `execute(operation, variables)` (HTP-R13, HTP-R17).
- Artifacts: selected exchanges as `application/vnd.contractor.http-exchange+json`
  under frozen `http-exchanges` bindings
  (HTP-R74); convert output
  under `caido.output.*` (HTP-R93).
- Controlled identity assignment:
  [`engagement-allocation.schema.json`](../../../api/v1alpha1/engagement-allocation.schema.json);
  private material follows CTL-R168, local execution AUX-R104 and bounded results
  HTP-R145. Model-facing HTTP tools choose requests and credentials explicitly.
- Headers: the request tag `X-Request-Id` (HTP-R98).
- Configuration: `worker.caido` and the `tool-http` route of `http-proxy@1`,
  specified in [Runtime configuration](../configuration/runtime-config.md);
  endpoint and timeout rules in HTP-R10 to HTP-R12.

## Limits, failures and errors

Limits ([registry](../platform/limits.md)):

- LIM-HTP-1 — `worker.caido` `requestTimeoutSeconds` of 1..120 seconds
  (HTP-R12).
- LIM-HTP-2 — at most 64 headers and query keys (HTP-R23).
- LIM-HTP-3 — session default plus request headers of at most 48 KiB (HTP-R24).
- LIM-HTP-5 — encoded request body of at most 1 MiB (HTP-R27).
- LIM-HTP-6 — `http_request` timeout of 1..120 seconds (HTP-R28).
- LIM-HTP-7 — at most 10 redirects (HTP-R31).
- LIM-HTP-8 — URL of at most 8192 UTF-8 bytes after encoding (HTP-R32).
- LIM-HTP-9 — at most two retries after the first attempt (HTP-R54).
- LIM-HTP-10 — retry waits of 0.25 seconds and 0.5 seconds (HTP-R54).
- LIM-HTP-11 — `Retry-After` honoured up to 5 seconds (HTP-R54).
- LIM-HTP-12 — response status 100..599 (HTP-R58).
- LIM-HTP-14 — text preview of at most 8192 characters (HTP-R60).
- LIM-HTP-15 — response body of at most 16 MiB (HTP-R62).
- LIM-HTP-16 — `http_read_body` slice of at most 8192 characters or bytes
  (HTP-R68).
- LIM-HTP-17 — at most 128 history summaries (HTP-R70).
- LIM-HTP-18 — latest 128 exchanges shared by HTTP and Caido (HTP-R71).
- LIM-HTP-19 to LIM-HTP-29 — Caido common limits (HTP-R87).
- LIM-HTP-30 — request detail binary preview of 6144 bytes (HTP-R90).
- LIM-HTP-31 — Automate delay of 0..60000 ms (HTP-R106).
- LIM-HTP-32 — zero Caido request retries for Automate (HTP-R106).
- LIM-HTP-33 — 64 MiB serialized capture buffer, with oldest-first eviction (HTP-R71).
- LIM-HTP-34 — at most 100,000 JSON values and depth 32 in a Caido response (HTP-R87).
- LIM-HTP-35 — at most 1 MiB of compact UTF-8 JSON per Caido tool result (HTP-R87).
- LIM-HTP-37 — 128 cookies and 65536 encoded cookie-session bytes (HTP-R128).
- LIM-HTP-36 — one bounded indexed sitemap snapshot per allocation (HTP-R87, HTP-R126).
- LIM-HTP-38–41 — retired automatic-authentication limits (HTP-R142).
- LIM-HTP-42 — retired preflight summary bounds (HTP-R145).
- The generic Artifact payload limit (LIM-ART-4) belongs to
  [Artifact store](../artifacts/artifact-store.md); the host-name bounds and
  the allowed-target-network count belong to
  [Security](../platform/security.md); the finding evidence limits, including
  the 64 KiB request and response header block (LIM-FND-8, HTP-R24, HTP-R25,
  HTP-R58), belong to [Findings](../findings/findings.md); the 16-byte secret
  length of the shared substring policy (LIM-OBS-3, HTP-R95) belongs to
  [Observability](../platform/observability.md).

Failure outcomes ([failure model](../platform/failure-model.md)):

- FAIL-HTP-1 — sending an `http_request` attempt or redirect hop (HTP-R7,
  HTP-R30, HTP-R55, HTP-R76).
- FAIL-HTP-2 — buffering after target execution (HTP-R44, HTP-R77).
- FAIL-HTP-3 — reading a buffered body through `http_read_body` (HTP-R69).
- FAIL-HTP-4 — Caido read-only queries and polling (HTP-R82, HTP-R109).
- FAIL-HTP-5 — storing a Caido request-detail exchange (HTP-R89, HTP-R91).
- FAIL-HTP-6 — Caido GraphQL mutations (HTP-R102, HTP-R103, HTP-R108).
- FAIL-HTP-8 — cookie restore and checkpoint (HTP-R131).
- FAIL-HTP-7 — creating `caido@1` during prepare (HTP-R114).
- FAIL-HTP-9 — allocation-private target material preparation (HTP-R140).
- FAIL-HTP-10 — supplied-cookie use and response updates (HTP-R141, HTP-R144).

Entity lifecycle ([lifecycle](../platform/lifecycle.md)):

- LIFE-HTP-1 — HTTP session state (HTP-R37, HTP-R38).
- LIFE-HTP-2 — outgoing exchange store records (HTP-R38, HTP-R71).
- LIFE-HTP-3 — selected HTTP evidence artifacts (HTP-R38, HTP-R72).
- LIFE-HTP-4 — HTTP clients, Caido sessions and allocation secrets (HTP-R42,
  HTP-R115, HTP-R125).
- LIFE-HTP-5 — unselected captures, without durable retention (HTP-R77).
- LIFE-HTP-6 — traffic captured by Caido (HTP-R97).
- LIFE-HTP-7 — private controlled identity generations (HTP-R146).

Errors ([registry](../platform/errors.md)): `http_request_invalid`,
`http_request_failed`, `http_response_invalid`, `http_response_too_large`,
`http_body_not_found`, `caido_not_configured`, `caido_request_invalid`,
`caido_request_failed`, `caido_response_invalid` and `caido_response_too_large`
(HTP-R122). `http_target_denied` and `caido_target_denied` are owned by
[Security](../platform/security.md). The Caido `not_found` and `rejected`
outcomes are domain results, not error codes (HTP-R91, HTP-R111).

## Security

- Authority: only AgentTemplate selection makes these tools model-visible, and
  labels configure infrastructure only (HTP-R2, HTP-R3, HTP-R4, HTP-R123).
- `http_read_body` reads only allocation-created IDs; selected evidence bindings
  and their finding association are Server-owned (HTP-R66, HTP-R67, FND-R160).
- Infrastructure endpoints and credentials never reach the model (HTP-R5,
  HTP-R36, HTP-R41, HTP-R112, HTP-R61).
- Destinations: invalid hosts never reach a resolver, proxy or Caido (HTP-R33);
  the target policy applies on the forward-proxy route (HTP-R47 to HTP-R52) and
  to Caido Replay, Automate and active workflows (HTP-R107).
- Cross-origin redirects never carry session or Project credentials (HTP-R39,
  HTP-R45).
- Caido-captured traffic is scrubbed of injected credentials (HTP-R94 to
  HTP-R97).
- Caido GraphQL is static-operation-only (HTP-R17, HTP-R79).
- Allocation teardown erases credentials and handles (HTP-R37, HTP-R42,
  HTP-R115, HTP-R125).
- The shared target policy, its host syntax and its denial codes are owned by
  [Security](../platform/security.md).

## Observability

- Metrics content (HTP-R120) and metric planes (HTP-R121).
- Request tags for proxy-history correlation (HTP-R98).
- Header removal from retained metrics (HTP-R61).
- The adapter owns its safe metrics (HTP-R16).

**HTP-R135.** HTTP capture and selected Caido history/detail/completed replay
results may notify an optional transport-neutral allocation subscriber before
model-output redaction and evidence-buffer admission. Caido adds no provider call
for notification; native sitemap nodes without methods do not imply GET requests.
Observation frames carry bounded
attempt metadata only, with no matching-secret list or sitemap-only session
generation. The subscriber does not infer identity or authentication state; actual
HTTP credentials, cookies and sessions retain their existing behavior. Runtime tools own source
preprocessing into the shared normalized observation contract, including UTC timestamps and bounded
omission facts for invalid provider rows. They do not own sitemap domain grouping,
persistence, publication retry or drain. The automatic subscriber cannot add
sitemap failure fields to tool results, repeat target traffic or replace its
outcome. Caller cancellation remains joined. [SMT-R18](../artifacts/project-sitemap.md)
through [SMT-R25](../artifacts/project-sitemap.md) own collector and selected-source behavior.

**HTP-R136.** The private recent Runtime HTTP capture retains its first captured request-attempt's
start timestamp and optional pinned deployment marker with the same
invocation ownership, count/byte eviction and teardown as its exact capture
bytes. Metadata is charged to the existing buffer byte bound. Audit result
selection may retain one of these captures through AWC-R126; selection performs
no target request, history enumeration or durable write. Model arguments cannot
set observation facts. A generic Caido history read does not establish the
original observation instant and cannot manufacture one from read time.

## Invariants

These properties follow from the cited requirements, which are authoritative.

1. The forward proxy and the Caido control API are different typed
   configurations (HTP-R8, HTP-R124).
2. Labels configure infrastructure but never grant model-visible tools
   (HTP-R4, HTP-R123).
3. Infrastructure endpoint and credential values never enter prompts or tool
   arguments (HTP-R5).
4. Generic HTTP response status is data; transport or routing failure is an
   error (HTP-R56).
5. Caido GraphQL is static-operation-only and bounded at every input and output
   (HTP-R17, HTP-R79, HTP-R87); tests
   `test_caido_static_operation_variable_and_response_shape_bounds` in
   [`runtime/tests/test_http_caido_security.py`](../../../runtime/tests/test_http_caido_security.py)
   and `test_static_authenticated_and_guest_operations_are_exact_and_detach` in
   [`runtime/tests/test_caido_adapter.py`](../../../runtime/tests/test_caido_adapter.py).
6. Allocation teardown erases all session credentials and client handles
   (HTP-R37, HTP-R115, HTP-R125); test
   `test_close_erases_session_and_fresh_allocation_starts_empty` in
   [`runtime/tests/test_http_toolset_lifecycle.py`](../../../runtime/tests/test_http_toolset_lifecycle.py).
7. The target policy classifies resolved addresses: direct HTTP connects only
   to a checked address, Runtime endpoints and metadata are never reachable,
   and loopback and link-local destinations need the Project target or an
   operator network ([Security](../platform/security.md)). Proxied name
   resolution and scanner re-resolution remain outside that pin; a deployment
   requiring a closed boundary uses proxy or network policy (HTP-R50). Tests in
   [`runtime/tests/test_http_target_policy.py`](../../../runtime/tests/test_http_target_policy.py)
   and
   [`runtime/tests/test_caido_target_policy.py`](../../../runtime/tests/test_caido_target_policy.py).
8. Reserved HTTP and Caido IDs and tags are monotonic and never reused after an
   ambiguous or cancelled operation (HTP-R75, HTP-R76, HTP-R102, HTP-R99);
   tests
   `test_http_cancellation_during_capture_preserves_id_and_does_not_commit_cookies`
   and
   `test_cancelled_caido_mutation_consumes_opaque_tag_and_slot_remains_usable`
   in
   [`runtime/tests/test_http_caido_concurrency.py`](../../../runtime/tests/test_http_caido_concurrency.py).

## Examples

The two request paths:

```text
model -> http_request(target URL) -> optional tool-http forward proxy -> target

model -> caido_history/static operation -> caido-graphql@1 handle
                                      -> configured Caido /graphql endpoint
```

A complete `worker.caido` RuntimeConfig example is in
[Runtime configuration](../configuration/runtime-config.md).

## Non-goals

- Arbitrary GraphQL queries or user-defined Caido schema extensions.
- Automatic PAT-to-access-token exchange and refresh.
- A Server-side HTTP allow/deny policy editor or network sandbox.
- Per-Run allowed target networks in RuntimeConfig labels: the operator setting
  is per Runtime Agent process.
- Streaming multi-gigabyte downloads and binary artifact chunking.
- Automatic Skill-to-Toolset dependency installation.
- UI-specific Caido panels or an HTTP history browser.
- Reconciling Caido findings into a separate Contractor domain model.

### Controlled Audit HTTP and explicit credentials

**HTP-R137.** A model-selected request uses the same canonical URL for scope
matching and transmission: exact origin, segment prefixes, exclusions winning,
explicit methods and assigned credential origins. Runtime checks this scope
locally; a read-only route declares `methods: [GET, HEAD]`. Every resolved address must pass route CIDRs and protected
checks; one denied answer rejects the whole set. Loopback, link-local,
unspecified, multicast and metadata addresses remain forbidden. Server supplies
its infrastructure hostname/address-port denyset; Runtime resolves those aliases
again and denies the union. Unknown protected resolution fails closed. A fresh
connection pins a numeric address, preserves Host and SNI, verifies TLS and the
connected peer. It never silently uses a proxy or ordinary HTTP fallback.

**HTP-R138.** The existing monotonic allocation control lease is checked at
connect/TLS/read/write and immediately before the first application write.
TLS negotiation is not an application request. A local first-write flag is set
before entering the write, because an exception may follow a partial write;
it prevents automatic retry and supplies the conservative call-level Boolean
in HTP-R155 without exposing native exchange state. The
controlled engine supports HTTP/1.1 keepalive and HTTP/2 multiplexing; HTTP/1.0
responses are rejected and HTTP/3 is not advertised. A reused connection belongs
to one credential identity and exact origin. Every attempt, including reuse,
passes fresh scope/DNS admission; a native queue cannot retain a cancelled or
expired request for later sending. The application-write flag may conservatively
mark a queued HTTP/2 send as possibly sent. The whole call is bounded by its
request timeout and allocation lease; ordinary Scheduler/Audit cancellation owns
wider deadlines. Cancellation resets the exact HTTP/2 stream where possible;
a shared connection failure may terminate other active streams. Cancellation
and release join all owned callbacks, streams and tasks. Before releasing an
exchange, Runtime marks it closing and stops/joins its pending TCP establishment
and TLS callbacks, including TLS work already running in a thread. Cancellation
or timeout cannot finish while that work can still resume the request. Native
request headers, data, trailers and end events require a live non-closing exchange
at dispatch and at the encoder, including queued HTTP/2 sends. Teardown/error
commands remain permitted; healthy established connections stay reusable. Retiring a target connection
also cancels and joins its pending or dispatching native keepalive timers and removes
their command routes before releasing protocol state. Retention cannot depend on
past closed-connection count or timer expiry; other live connections keep their
native keepalive scheduling.

The Runtime owns one lazily initialized, pinned mitmproxy 12.3.1 native
Master. Each allocation owns a session with separate options, TLS configuration
and trust files, connection pools, flows, ingress capabilities and cleanup. A
stable `ctx.options` proxy resolves task-local options; target and ingress
callbacks install that context, which propagates to joined worker threads.
The common owner serializes native certificate initialization, which temporarily
changes the process umask, and joins it before another session initializes TLS.
Access without an owning context fails closed. The implementation-neutral module is `adapters.bridge`; its existing
IPC handle and classified failures belong there. The concrete `MitmproxyEngine`
and native protocol/lifecycle internals belong to `adapters.bridge.mitmproxy`,
selected by HTTPTransport's existing composition point. Its native HTTP layers
own parsing, framing, HPACK, flow control and TLS.
Contractor owns admission, session state, counters and bounded result assembly.
Programmatic requests enter the native HTTP layer as messages; scanner ingress
uses that allocation session and delegates each target exchange to its owner. There is
no controlled httpcore fallback, flow archive or replay addon. Native callbacks
fail closed; library diagnostics cannot forward request/response content or
credentials. TLS key logging from process environment is disabled on both
local and target contexts before handshake. The embedding does not replace the process asyncio task factory
or exception handler. Allocation cleanup joins only its operations and removes its private state and
certificate files; other sessions continue. Process shutdown joins every
session before restoring native context and logging state. A failed join or
deletion retains exact cleanup handles for retry.

Socket termination and resource cleanup are separate outcomes. A peer reset or
broken pipe returned by the joined close wait is confirmed cleanup only when
the owned socket descriptor is closed. A closing flag alone is insufficient.
The lifecycle owner then retires that exact writer and continues erasure;
repeated or concurrent close joins the same in-flight close. Native connection
tasks remain owned through retirement even after removal from the transport
registry, and their outcomes are retrieved. Successful/cancelled tasks are
released immediately; a failed task remains until its error is delivered to
its joining owner. Already delivered errors do not poison a later cleanup retry.
Other close/callback errors, unconfirmed joins, timeout and file-removal failure
retain the existing fencing and fatal-stop policy. A completed HTTP response
survives a later reset; an incomplete response remains a classified failure,
and neither outcome grants permission to replay a possibly sent request.

Rationale: a completed asyncio close waiter may retain the peer's reset even
after the socket closes. Broad error suppression or checking only is_closing
could discard live resources; requiring an error-free wait forever could retain
a dead socket forever. Keep this classification at the common native lifecycle
owner for outgoing connections and scanner ingress. Revisit the completion
proof when changing the pinned transport/runtime implementation; real-socket
cleanup and same-process allocation reuse remain the acceptance boundary.

**HTP-R139.** Each redirect and retry passes fresh local scope/DNS admission
and consumes the allocation's configured request/rate/concurrency allowance.
Validate raw Location before resolution can erase forbidden syntax. Preserve the
canonical path/query for transmission. One logical request permits five redirects
and at most one retry for GET, HEAD or OPTIONS after a proven pre-send connect/TLS
failure. A write method, any entered application write and every received HTTP
status preclude automatic transport retry. The whole call includes queue wait,
redirects and body read. Its original deadline covers the controlled session lock;
obtaining the lock never restarts the network timeout. Common HTTP framing/buffering bounds still apply;
configured request/response-body limits may tighten them. Do not decompress or
re-encode bodies: native messages carry raw bytes and preserve Content-Encoding.
Native target equality uses exact path/query components (including an empty `?`)
and bracketed IPv6 authority; it must not depend on lossy library URL rendering.
Scanner ingress validates the original absolute-form target against canonical_url
before native parsing or path extraction can erase forbidden syntax (including
fragments or noncanonical authority). Reconstructed native URL and Host/authority
checks remain additional admission checks; rejection sends no target traffic.
Scanner response framing preserves HEAD/304 Content-Length metadata, omits a
204 body/Content-Length, and otherwise measures the raw transmitted bytes. HTTP/1.1 chunk size/extension
lines and incomplete trailers have bounded parser retention (the common header
byte bound plus one native input chunk), independently of returned body bytes.
Trailer metadata shares the message header count/byte budget and is validated
by the native parser, then discarded; it cannot become initial headers, cookies
or evidence. Both target responses and scanner ingress apply these bounds.
Each next origin must satisfy scope and assigned credential origins. Strip manual
Cookie/Authorization on origin change. 303 and POST 301/302 change the method to
GET and drop body/content headers. No request settlement or journal RPC occurs.

**HTP-R140.** `http_request` has a separate optional `credential_id`. The exact
ID selects one immutable credential assigned to this allocation. Omission applies
no assigned credential and uses the anonymous cookie jar; no URL-based selection
or Project auth/checkpoint inheritance occurs. Selected credentials cannot be
combined with manual Authorization. Basic/Bearer/cookie credentials also reject
manual Cookie. API-key identities reject caller headers, query names (after URL
decoding) and cookies that collide with configured fields or learned cookies;
disjoint explicit cookie parameters remain usable. API keys are injected only at
the private send boundary; URL provenance retains the caller's logical URL.
Every captured attempt replaces each header identified by the transport as
Runtime-injected with `[runtime-credential]`, regardless of its name, case or
value length. Result and Finding evidence consume this same masked capture;
caller-owned header values remain unchanged.
Scanner diagnostics redact raw and URL-encoded query secrets. Missing/foreign IDs fail before
target bytes, without fallback. HTTP tools share the
allocation-owned controlled transport and isolate jars by credential and exact
origin. Credential material arrives only via private prepare (CTL-R168).
Supplied cookies start host-only; response Domain cannot authorize sibling
origins. The common HTTP session core owns matching, encoding, validation,
expiry and bounds; controlled HTTP writes no cookie checkpoint.

**HTP-R141.** Configured material proves no observed principal. Role/tenant
remain declarations. 401/403 and other received statuses are completed HTTP
outcomes; they neither prove expiry nor choose another credential. Every other
assigned credential retains independent state.

**HTP-R142.** Closed contracts accept anonymous, Basic, Bearer and supplied
cookies, and combined header/query/cookie API keys. No login recipe, extraction, control request or refresh operation is
supported. Unsupported fields/kinds fail strict admission before target I/O.
Automatic authentication needs a separately specified production caller.

**HTP-R143.** Supplied cookies satisfy RCF-R184. Initial jars and prospective
updates remove expired entries from every origin before aggregate cookie/byte
bounds and before publishing or sending state. `http_credentials` lists only
a bounded Audit-assigned catalog (ID, kind, declared role/tenant and origins).
`http_credential_read(credential_id)` explicitly returns those credential values
to the model when needed; it cannot read outside this allocation's assignment.
Automatic transport projections, Agent Cards, public errors, telemetry and the
allocation metadata contain no credential values. Tool instrumentation remains
content-free. Explicit raw-value access discloses secrets to the Worker context;
the Worker must not copy them into reports or artifacts. Once disclosed, arbitrary
model-authored content cannot provide an origin-bound secret-use guarantee.
The Audit author owns this explicit access decision; revisit it if credentials
must remain outside model context. Prefer credential_id for ordinary requests.
No private service credential API is added.

**HTP-R144.** Invalid/oversized cookie updates clear that credential's jars and
stop redirect continuation; the completed physical response stays available.
An identity with supplied cookies becomes blocked when no sendable cookies remain, without
anonymous fallback. Basic/Bearer and anonymous calls may continue independently.
`http_session_clear` drops learned cookies and blocks cleared identities with supplied cookies;
it cannot restore supplied material. Concurrent calls snapshot credentials/cookies
under a short identity lock; response cookie updates use that lock and the
snapshot epoch. A clear invalidates queued sends and rejects stale response
updates, so an in-flight response cannot restore a cleared jar. It does not
hold the identity lock across network I/O. Controlled session defaults permit only
non-auth headers; raw auth values can be supplied per request without
credential_id. Controlled HTTP failures are nonretryable tool results; no
possibly-sent classification or automatic write replay is exposed. Users supply replacement
material for a later allocation; no login or refresh runs.

**HTP-R145.** Prepare is passive: no target DNS, connection, discovery or
identity/URL sweep. The model chooses requests from its materials/tools. Runtime
uses the optional HTTP limits carried in this engagement's allocation, under
LIM-HTP-43. Omitted fields impose no engagement limit; there are no process/env
quota settings or quota defaults. Rate state is constant-size and allocation-local.
Each attempted connection, redirect and permitted retry passes the configured
RPS admission. Engagement has no total request quota. Ordinary Run/Audit/Worker
budgets bound execution (AUD-R242, AUX-R106). Fresh allocations start fresh
rate state and jars. Interactive bodies, history and read_body remain bounded
private allocation buffers until explicit selection under HTP-R150. Capture
provenance does not establish a vulnerability or machine proof. There is no
startup result, identity-summary or request-journal RPC.

**HTP-R146.** Abort, finalize, cancellation, lease loss, failed preparation and
release join owned tasks and streams before clearing cookies, credentials and
handles. Epochs and handles remain allocation-local. CTL-R169 uses ordinary
allocation cleanup, with no separate transport-stop protocol. Cleanup failure
keeps the allocation fenced. LIFE-HTP-7 owns this memory-only lifecycle.

Rationale: the selected engagement is the single HTTP authority for an
allocation. Runtime owns execution and local limits; Server owns admission and
ordinary Audit/Run lifecycle. Reopen action classes/test-data only for a real
Workflow that creates test objects and cleans them up. Reopen distributed
request accounting only with an explicit requirement independent of allocation
count; aggregate request overrun is an accepted Audit-author risk.

Network-policy boundary: controlled HTTP receives only Runtime-owned protected
endpoints and a DNS resolver from process composition. Allowed routes, address
ranges, identities and optional HTTPLimits come from the exact engagement
allocation. The process TargetPolicyConfig used by standalone tools neither
supplies nor widens that assignment's scope or limits. Generic names are shared
across security Workflows; a pentest is a Workflow choice, not a transport type.


### Local HTTP bridge for scanners

**HTP-R148.** A scanner that can use the allocation's HTTP transport connects
to a private loopback HTTP proxy bridge. An unpredictable per-invocation
capability is passed in a private file, not argv or environment. The listener
opens no target tunnel: HTTPS CONNECT terminates TLS locally, then each HTTP
request delegates to the same allocation HTTP owner as HTTP tools. That owner
checks canonical URL/Host, origin/path/method/CIDRs, DNS/peer, protected services,
TLS, assigned credential and optional HTTP limits. Inbound proxy/hop headers
never reach the target. Scanner-added cookies are discarded in favour of the
Runtime's exact-origin jars. Native HTTP/TLS layers implement this ingress;
its per-invocation listener and capability remain under the existing allocation
lifecycle. HTTP/1.1 and HTTP/2 are accepted; HTTP/1.0 and protocol upgrades are
rejected. Common HTTP framing and body bounds apply; there
is no default engagement quota or per-request Server authorization.

**HTP-R149.** The entire scanner invocation is registered with the allocation
HTTP owner. Cancellation, lease loss, timeout, failed preparation and release
join the child process, bridge listener/handlers and target streams before
scratch removal and credential cleanup. An empty TCP reachability probe gains
no authority and is not a target attempt. A failed admitted exchange cannot
become a successful scan just because the child exits zero. The first concrete
consumer is Nuclei (SCN-R259 through SCN-R263). Other HTTP scanner adapters may
reuse this boundary after real conformance; TCP/DNS or unintegrated subprocess
paths remain outside its authority. No scanner-specific fields are added to
engagement and no new persistent lifecycle or request journal exists.

The first failed exchange fences that bridge invocation before another request
can delegate to the allocation owner, including a native scanner retry on a
new proxy connection. This fence is independent of subprocess termination
scheduling. Controlled ffuf uses this guarantee under SCN-R268.

**HTP-R150.** A model may select invocation-owned Runtime HTTP request IDs
through HTTP entries in common `sources` for `evidence`, `finding` and `fact`.
Audit evidence is selected during work; final `submit_result` and `submit_results`
accept only judgments. An entire selection resolves before owner acceptance; missing, evicted or foreign captures are explicit gaps. Execution alone
publishes no exchange. Runtime assembles the standalone envelope defined by
FND-R160–162 and publishes only selected exchanges through ordinary create-only
Artifact PUT in `http-exchanges` (ART-R144). The natural binding name uses the
original invocation/source/request identity, independently of any result or Finding.
Committed selection/replay uses the same exact content after volatile eviction;
judgment correction still obeys the collector's captured internal generation. The existing collection
limit of 256 selected evidence records and 8 MiB encoded data applies to selected
Artifact bytes plus conclusion metadata (LIM-AWC-5/6); buffer capacity grants no
additional durable quota. Two writes and one bounded read-back reconcile an
ambiguous selection through the existing Artifact CAS helper, within at most
three request-timeout budgets plus one second and the owning invocation deadline.
No target request repeats for persistence recovery. Cleanup/restart may discard
unpublished captures; committed evidence does not itself prove result acceptance.
Ordinary result collection validates exact frozen capture content and provenance,
adds it only to its owning member's trusted evidence set, and retains it through
ordinary Audit Artifact forks. Finding selection uses the same envelope and
Artifact owner; its receipt remains independent. No traffic archive or spool exists.

**HTP-R154.** Controlled HTTP exposes the exact authorized origin whitelist in the
request tool description before the first request and in a `http_target_denied`
result. Its scope projection includes route methods/path prefixes, exclusions and
identity/credential origin restrictions; it omits credential values, protected
infrastructure destinations and private address rules. DNS/IP checks remain
mandatory and are never delegated to the model. Scope comes only from the pinned
allocation, within LIM-AUD-32/33 bounds; it never broadens authority. Invalid tool
arguments and credential choices carry bounded Runtime-authored repair guidance.

**HTP-R155.** Controlled HTTP distinguishes DNS resolution (`http_dns_failed`),
TLS (`http_tls_failed`), connection/interrupted exchange (`http_connection_failed`),
timeout (`http_timeout`) and malformed target response (`http_response_invalid`).
The model gets the concrete safe reason and `request_may_have_been_sent`; an
uncertain result is a property of the failure, never an extra retry category.
The Boolean covers the whole logical call: DNS failure is false only when no
earlier redirect/retry attempt entered an application write; a failed redirect
after a sent POST remains true. A timeout after send is true. Messages contain
Runtime-authored text, never native/provider exception text. Existing bounded
pre-send safe-method retries are internal; no automatic replay follows a possible
send. Controlled failures are non-retryable hints, not authority to resend.
HTTP status responses, including 401/403/404/429/5xx, remain ordinary response data.
The ordinary non-controlled client keeps its existing status retry policy.

**HTP-R156.** Fatal native bridge infrastructure failure (`http_bridge_failed`)
and ended allocation authority (`http_allocation_closed`) unwind Worker execution
as non-retryable failures, with no ordinary model tool result or subsequent model
call. Secondary cancellation of parallel tools preserves the originating fatal
code and the Worker stops accepting work after joined cleanup. Failure to start
the scanner's local proxy listener is also `http_bridge_failed`.
Native target network failures remain HTP-R155 outcomes. Cancellation uses
the existing joined lifecycle and is re-raised, never a retryable model result.
Shared scanner proxy ingress preserves fatal transport signals to its caller.
RPS waits keep the current call pending, honor its original deadline and
cancellation, and recheck authority before sending; no blanket error sleep,
response backoff or repeated-error threshold is introduced.

**HTP-R158.** The existing controlled `http_request` description includes
allocation-local configured rate/concurrency/body limits and effective body
ceilings in bytes from the execution owner's shared calculation. Omitted
fields impose no engagement bound, not unlimited tool bodies. This fixed safe
projection extends authorized scope without credentials, mutable rate state,
a remaining-request count or another status tool. It is built with the tool;
existing possibly-sent errors and their no-automatic-repeat advice are retained.


### Optional allocation OpenVPN egress

**HTP-R162.** Immutable operator startup configuration may select exact controlled
HTTP origins for Linux IPv4 OpenVPN egress. It names one root-private inline
profile, explicit IPv4 lab prefixes and bounded exact hostname aliases. The
Runtime remains unprivileged; a sealed local helper owns TUN, private source
routing, the output fence, OpenVPN and private copies. The helper is installed
through the trusted deployment boundary, not from model-provided commands.
Ordinary Server/Gateway clients and allocations without selected origins keep
their ordinary networking. Global default routes and DNS/hosts never change.
Sandbox profiles do not inherit this capability.

**HTP-R163.** Prepare is passive. The first HTTP/scanner caller starts one shared
allocation-owned startup with a separate bounded deadline clipped by the
confirmed lease. One caller cancellation does not detach or stop the shared
startup. Readiness requires OpenVPN management state, the owned interface/address,
source route and output fence; no target request is a readiness probe.
Before assigning the proposed source, the HTTP policy rejects any protected
infrastructure address regardless of port; the helper also rejects existing
host interface subnets and peers. This prevents a local-address route from
redirecting ordinary infrastructure traffic. Native
engine sockets bind the verified IPv4 source before connecting; canonical
URL/Host/SNI, TLS verification, engagement scope and protected-service checks
remain authoritative. Alias resolution is target-only and cannot replace
protected-service resolution. Mixed assignments cannot bypass the selected
egress. IPv6 VPN destinations are rejected before target writes.

**HTP-R164.** Loss of VPN readiness is terminal for that allocation egress. New
writes stop and active native exchanges/pools are closed and joined. Missing
lab routes select an unreachable private-table default rather than main; an
output fence rejects the VPN source outside its TUN. There is no reconnect or
automatic replay of possibly sent writes. Ordinary allocation teardown joins
HTTP/scanners/native pools before stopping OpenVPN, then removes only exact
owned network objects and private copies. Failed cleanup retains handles/fencing
for retry and cannot acknowledge release. Parent EOF and control-lease expiry
independently stop the helper; kernel parent-death handling stops its client.
Startup recovery reconciles only sealed recorded ownership.

**HTP-R165.** A Runtime configured with OpenVPN accepts exactly one allocation
slot; incompatible startup settings fail before registration. The operator assigns
one Runtime host to each VPN client identity. Before network creation or VPN
authentication, the sealed helper takes an exclusive host-local lock on the client
certificate identity, also across copied profiles with different endpoints. A
conflicting owner fails closed without dialing or disrupting the active owner.
The lock remains held through joined cleanup; a failed cleanup does not unlock it
while the owner remains alive. Dead-owner recovery precedes another attempt.
Lock files are root-private stable identity handles and are not unlinked while
other processes could refer to them. Multiple hosts using the same VPN identity
remain an operator deployment error; shared cross-host VPN admission is not
provided. Reopen this boundary when a concrete deployment needs multiple VPN
identities or concurrent tunneled allocations on one Runtime.


Boundary decision: source binding preserves native HTTP/TLS ownership. A
namespace socket broker would replace network I/O and add a second transport
mechanism; whole-host VPN would affect infrastructure clients. Reopen this
choice only for a concrete IPv6/non-Linux or controlled-sandbox caller. Linux
conformance requires real OpenVPN server/client, lab and normal-route observers,
route loss and exact cleanup, under the explicit privileged integration gate.

### Model-free deterministic HTTP Probes

**HTP-R166.** `http-probes@1` exports `execute_probe_plan` only to an explicit
`tool@1` Worker with controlled Audit HTTP and an Artifact client. It performs no
model call. Its exact JSON plan uses `contractor.http-probe-plan.v1` and contains
one through four ordered requests under LIM-HTP-47. Every request declares
`anonymous`, `actor`, `cross_owner` or `admin_control`. Anonymous has no assigned
credential; every other mode requires an available exact `credential_id`.
Anonymous 401 is response data and permits the next request. Any other 401 ends
the Probe as `credential_rejected` without another target request or auth retry.
Other controlled transport, scope, body, redirect, timeout and possibly-sent
rules remain unchanged. HTTP 200 is an observation, never an automatic Finding.

The request fingerprint covers method, URL, query, headers, body, redirect
behavior and credential identity. Exact repeats in one plan or the supplied
ledger are rejected before transport; a different actor or body is distinct.
The bounded cumulative ledger admits at most 128 executed requests and never
evicts history. Exhaustion rejects new admission. A plan, transport or capture
failure does not authorize replay of a possibly sent mutation.

The primary tool report contains bounded response observations, exact published
HTTP exchange refs and the cumulative ledger. That exact primary report is a
valid `ledger_ref` for the next Probe, allowing ordinary `task-results` to route
deduplication state without exposing another Run's local request IDs as evidence
selectors. The separate required ledger output contains the same ledger. Both
advance only through the ordinary tool Worker publication path. The Executor
uses `ControlledHTTPSession` and `HTTPExchangePublisher`; no new transport,
credential store, cross-Run history database or Finding store is introduced.
