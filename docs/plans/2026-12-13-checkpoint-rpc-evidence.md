# V567-019 · Planner checkpoint confirmation

**Retain separate accounting and publication.** Runtime can have a complete provider response with valid usage and still fail when the SDK returns. The server must charge that response once. Publishing a checkpoint in the same step would expose a generation which Runtime cannot adopt. Dropping the operation on an SDK error would lose the charge. The existing protocol already handles this distinction.

## Reproduction

The measurement runner and the fault tests are in revision `60a667279`, based on local main `fca57d59f`. Run from the repository root with the locked Runtime environment and `CONTRACTOR_TEST_DATABASE_URL` set to disposable PostgreSQL.

```sh
make runtime-venv
python3 tests/e2e/testdata/checkpoint/measure.py
go test -race -count=1 -tags=integration -run 'TestPostgresRuntimePlanner(CheckpointRequiresAcknowledgedMarker|CompactorOutcomeAccounting)' ./internal/planner/streamline
(cd runtime && .venv/bin/python -m pytest -o addopts= -W error -q tests/test_planner_{gateway,loop,host}.py)
```

The test overlays five source files in a temporary directory, checking Git blob identities before and after applying the patch. Go builds a native Server against that overlay. The child Runtime imports the corresponding temporary Python package. Each process case uses a private database, mTLS, a loopback scripted Gateway and the existing Worker compaction workflow. The optional capture label configures Planner export to the local test collector. Measurements retain only approved operation names and numbers. No production probes or wire changes ship.

## Scope of the timing

The interval begins with allocation RPC encoding and ends on returning from allocation RPC decoding. Bytes are exact protobuf message sizes without gRPC framing or headers. Codec time covers Runtime conversion inside the worker thread and Server domain decoding and encoding. Queue time includes thread handoff, scheduling and stub setup. Transport is the measured RPC wait less the instrumented handler interval, so it includes gRPC, TLS, scheduling and interceptors. It cannot isolate network latency. Checks cover Server input and result validation and grant checks. Host includes ordered admission, replay, operation-specific validation, accounting and storage. Summary validation, usage charge and the required PostgreSQL activity write are nested host measurements. Columns overlap only where explicitly identified. No time inside the model, ordinary Planner turns or Worker calls is included. This is a local scripted study under concurrent load.

## Observations

The retained matrix on the five input blobs of `7bd551e95` (also verified against `60a667279`) contains 16 complete process traces, two per cell. All ran, zero skipped, zero failed, zero incomplete, zero retries. The first generation has an empty previous summary. A genuinely empty ledger has zero eligible groups and yields zero possible checkpoint RPCs. The separate empty-ledger test checks this at the trigger threshold. For the first eligible case the scripted conversation has two closed groups, one selected and one protected. The large case adds 24,576 bytes of synthetic instructions to the first group. There is no live-model token inference.

One exploratory launch stopped during staged configuration loading before a Run and two smoke Runs used preliminary timing boundaries. All three are excluded from the matrix. No measurement was selected or discarded by duration. Source, retained and message sizes were identical within each pair. The time columns are per-cell median milliseconds.

| Planner | History | Capture | n | Source B | Retained B | Request B | Reply B | RPC interval ms | Removable ceiling ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Streamline | first | off | 2 | 592 | 5,215 | 497 | 328 | 21.137 | 3.470 |
| Streamline | first | on | 2 | 592 | 5,215 | 2,310 | 358 | 23.867 | 4.354 |
| Streamline | large | off | 2 | 49,744 | 54,367 | 502 | 328 | 15.470 | 2.815 |
| Streamline | large | on | 2 | 49,744 | 54,367 | 51,469 | 358 | 53.771 | 9.583 |
| Router | first | off | 2 | 592 | 5,367 | 497 | 328 | 13.926 | 2.268 |
| Router | first | on | 2 | 592 | 5,367 | 2,310 | 358 | 24.650 | 2.264 |
| Router | large | off | 2 | 49,744 | 54,519 | 502 | 328 | 15.083 | 3.017 |
| Router | large | on | 2 | 49,744 | 54,519 | 51,469 | 358 | 21.584 | 2.748 |

The 72 operations comprise 16 each of `context`, `before_compactor`, `after_compactor` and `checkpoint`, plus eight `model_content` calls. Main-model content events are excluded by sequence. Across 16 Runs the collector observed 16 charges of 420 tokens, 16 acknowledged generation-one markers and no duplicate calls. Each public attempt reconciled 13 calls (nine Worker, three main Planner and one Planner compactor) and 82,760 tokens with the counting Gateway.

| Component per checkpoint | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Codec, ms | 0.744 | 0.954 | 3.577 |
| Runtime queue and dispatch, ms | 2.770 | 4.738 | 23.272 |
| Transport residual, ms | 5.074 | 6.727 | 20.744 |
| Server envelope checks, ms | 0.026 | 0.049 | 0.508 |
| Server host, ms | 3.989 | 4.972 | 14.728 |
| ↳ Usage charge, ns | 208 | 333 | 458 |
| ↳ Summary validation, ns | 4,791 | 6,125 | 35,250 |
| ↳ Required marker, ms | 3.591 | 4.574 | 12.838 |
| All RPC intervals, ms | 13.262 | 20.196 | 61.040 |
| Removable ceiling, ms | 1.979 | 2.748 | 14.755 |

In the offline model, deleting only the last envelope changes the count from 72 to 56. This removes at most 1,720 of 224,600 protobuf bytes (76 or 77 request bytes plus 31 response bytes per checkpoint), before adding any required fields to the combined operation. Sum only checkpoint codec, queue and transport from the runner's numeric output to obtain the optimistic ceiling. It totals 61.036 ms over 16 cases. The full handler, summary validation, accounting and marker remain. The measured median of 2.748 ms is an upper estimate for this sample, with no production latency claim.

## Decision boundary and failure evidence

Each execution host belongs to the current Stage execution and Planner allocation. Replay requires the same sequence and byte-identical JSON encoding of the ordered operation. Only the last request and reply remain in memory. The Runtime can retry that request once on transport loss. A changed payload, gap or stale operation cannot repeat an effect. Restart clears this cache. A new host cannot replay an old checkpoint from the database.

| Point | Known facts and effects |
| --- | --- |
| `context` | Server supplies the objective, plan and retained byte count. Runtime can now select eligible groups and build the document. No model admission yet. |
| `before_compactor` | Runtime has measured final bytes and messages. Server checks retained memory, peak, generation and call budget, counts the model attempt and returns capture eligibility. Optional `model_content` stays in the same phase. |
| `after_compactor` | Server checks the response envelope and cost. It charges valid usage once before validating the summary. A successful response returns the authoritative summary and permits a later checkpoint. Neither side has advanced generation. |
| `checkpoint` | Only after a clean SDK return can Runtime add the accepted summary bytes to retained history and request generation + 1. Server rechecks generation, dispatch and retention. It records the required activity, then advances and invalidates history. Runtime adopts the generation only on acknowledgement. |

The retained limit is 32 MiB with a 1 KiB reserve per group or history entry. Peak is 64 MiB with two copies of the input. The tail is at most 1 MiB, the summary 16 KiB, the Gateway request 4 MiB, and each ordered request or result 4 MiB. There are at most 4,096 groups and 16 configured compactions. A combined candidate would still need these limits and would have to prove that merged arguments fit. No new retained cache is available.

The deterministic Go selection passed 30 tests and subtests with PostgreSQL and the race detector. The three Python suites passed 74 tests. Neither selection skipped a case. These fault checks are independent of timing.

| Injection | Observed split protocol | Consequence for a combined candidate |
| --- | --- | --- |
| Drop each reply and repeat immediately | The context, admission, accepted response and checkpoint replies replay identically. One call, eight fixture tokens and one durable marker on success. | Replay must encompass every effect. A transport shortcut cannot repeat the charge. |
| Missing or inconsistent usage | Runtime issues `model_failed` with unknown usage. Server maps that invalid response to `planner_gateway_invalid_response`. No invented tokens or marker. | Retain a failure path independent of summary acceptance. |
| Invalid summary or prohibited tools | `planner_compaction_failed` after valid usage is charged once. No new generation. | Rejecting the transaction wholesale would also roll back a required charge. |
| Late SDK exception with usable response | One `after_compactor` with ten fixture tokens. The original exception escapes before any `checkpoint`. | A combined success call would need a separate charge-only disposition. |
| Cancel during the provider call or before checkpoint admission | The cancelled model has no completed response. A disconnected pre-admission RPC writes nothing and its still-current request can be admitted once later if the Run is live. | Preserve the Run cancellation owner and distinguish pre-admission cancellation from lost acknowledgement. |
| Active Worker dispatch or wrong generation | `planner_operation_invalid`. Zero markers, original charge intact. | Recheck dispatch at actual publication. |
| PostgreSQL marker outage | `planner_session_unavailable`, one charge, zero durable markers and no generation advance. | A fused RPC cannot treat all effects as rolled back. |
| Marker persisted but storage acknowledgement lost | `planner_session_unavailable`, one durable activity, no in-memory advance. A repeat replays the failure. | Durable visibility and acknowledgement differ. Avoid a second append. |
| Fresh factory after termination | The old operation is unavailable. Counts read directly from PostgreSQL remain zero or one as above. | A durable replay journal would be a separate design with lifecycle and retention costs. |

An offline three-operation variant keeps `context`, admission and the optional content call. It would combine response acceptance with publication. It would need a reviewed cross-language contract, a charge-only variant for late failures, authoritative summary sizing before publication, replay and interruption semantics, and equivalent fault tests. Reconsider only if those facts can be resolved before publication and a representative repeated measurement shows material savings after subtracting the required work. Any wire proposal needs separate review.
