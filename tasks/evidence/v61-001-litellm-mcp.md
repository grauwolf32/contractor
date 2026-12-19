# V61-001: mixed ADK Worker and LiteLLM MCP qualification

The selected consumer is a test-only ordinary Worker with `local_lookup` and
read-only `docs-lookup`. The user selected this pilot and resumed V61 on
2026-12-19. No production service, deployment or live model is involved.

Run `make test-litellm-mcp-contract`. It starts the digest-pinned Gateway, its
own PostgreSQL and a local documentation/scripted-model fixture. It runs ten
mandatory cases, rejects skips and missing cases, joins the fixture processes
and removes its containers, database volume and network. Successful evidence
is written only after confirmed cleanup to `reports/litellm-mcp-contract.json`.
The retained adjacent JSON records the source commit plus hashes of any
uncommitted source files, exact image digests, package versions and counters.

## Verified boundary

| Item | Observed result |
| --- | --- |
| Gateway | LiteLLM 1.85.0, bundled MCP SDK 1.26.0; deployment image digest unchanged |
| Runtime | Python 3.13, ADK 2.16.1 and official MCP SDK 1.30.0, locked together |
| Protocol and routes | Negotiated MCP `2025-11-25`; exact `/docs/mcp` and `/mcp/` endpoints both work |
| Effective grants | A dedicated virtual key and a team-inheriting key list only `docs-lookup`; excluded tool/server calls execute zero upstream functions |
| Grant creation | Requesting servers outside the team's grant is rejected with HTTP 403, including for administrative key creation |
| Model identity | An ordinary `llm_api` inference key with no MCP grant cannot list or call the pilot tool; the key type alone is not an entitlement |
| Mixed turn | Ordinary function declarations preserve `docs-lookup`; the local function and one remote operation execute once and both results reach the next model request |
| Accounting | Two provider calls report 8 and 15 tokens; the actual Worker reports 2 model calls, 2 tool calls and 23 total tokens |
| Hard limit | With one admitted tool call, only the local function executes; the remote dispatch count remains zero, with 1 model call and 8 tokens |
| Business error | MCP `isError` becomes a distinct test-adapter `mcp_business_error`, preserving the MCP result and recording a failed tool operation |
| Lost reply | After the Gateway executes and completes one remote call, the client transport drops the reply; the Worker receives `outcome_unknown`, with exactly one client dispatch and upstream effect |
| Session lifetime | SDK contexts run in a private owner task; the lost-reply transport failure cannot cancel the Worker task. All SDK/Worker tasks join before the successful case returns |
| Redirect | `/mcp` is rejected after its initial request; no follow-up request receives the key |
| Secret separation | Neither the dedicated key nor the model key appears in the provider's recorded model input or the Worker metrics report |

The lost-reply fault is injected at the client transport after reading the real
Gateway reply. It proves no replay at that boundary, without claiming upstream
rollback, recovery from an arbitrary network partition or immunity to every
proxy fault. Those cases remain in the session and release tasks.

One client initialization, one list and one successful call caused two upstream
initializations in the mixed case. The permission matrix caused four. A client
session therefore provides no upstream state-affinity guarantee. This pilot
uses independent lookups; stateful services require separate qualification.

SDK 1.30 follows same-origin redirects independently of HTTPX's
`follow_redirects` setting. A response hook rejects redirects before the SDK can
follow them. Production routing must additionally enforce the approved endpoint
on every request. The test adapter is not registered in the production factory.

The archived direct-client implementation used ADK 2.8.0 and three model calls,
including an old result finalizer. The current Worker assembles its ordinary
result after the second response. No finalizer or direct-upstream client was
ported. Existing content-free metric identifiers normalize `docs-lookup` to
`docs_lookup`; function declarations and dispatch preserve the exact name.

## Production implementation assignments

The demonstration establishes the transport choice and the concrete mixed-turn
contract. It does not publish new production configuration or capabilities.

| Owner | Remaining contract and checks |
| --- | --- |
| V61-002 | Atomic `worker.mcp`, exact endpoint-bound `mcp-gateway-key@1`, strict configuration/credential validation, defaults, locks, deletion holds and shared fixtures |
| V61-004 | Case-sensitive exact selection, portable name/schema declaration contract, collisions, bounds, allocation discovery, native capability parity and rejected consumers |
| V61-003 | All-Stage Run pins, idempotent replay, Repeat, credential holds and consumer-only private delivery |
| V61-005 | Production SDK owner, every-request route/TLS/host guard, JSON/SSE admission, pagination and schema limits, discovery freeze, cancellation and release fencing |
| V61-006 | Production Worker adapter, bounded arguments/results, output validation, exact-name observations/history, ordinary budgets and activation after complete integration |
| V61-007/008 | Safe paged summaries, configuration requirements and the complete Operations/launch/Repeat UI |
| V61-009 | Real multi-agent Run, PostgreSQL and browser journey, retained pins and the full focused fault matrix |

The plan's connect/RPC, page/item/cursor, schema depth/node/byte, argument and
result ceilings remain proposed until their production readers and limit-plus-one
tests land in the assigned tasks. No limit is claimed verified by a small lookup.
Each implementing task updates its normative specification, registry, API and
shared readers with the code it owns.

Keep the model and MCP routes independent. Reopen this decision if the pinned
Gateway loses the demonstrated permission or accounting guarantees, or if a
selected service needs upstream session continuity or independent per-Worker
upstream identities. Direct upstream transport, REST and proxy auto-execution
are alternatives requiring an explicit transport/authority decision; none is a
fallback in this implementation.

References checked against the pinned code and real stand:
[LiteLLM MCP configuration](https://docs.litellm.ai/docs/mcp_config_reference),
[permissions](https://docs.litellm.ai/docs/mcp_control),
[Streamable HTTP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
and the [official Python SDK](https://github.com/modelcontextprotocol/python-sdk).
