# Worker handoff at eight allocations, 2026-12-14

## G15 on the demo

Read-only reconciliation of experiment `experiment-1d717a3aed35bcd15b3d6323ac68a806`
at revision `864ef557473b38dc3403518b843beadc0e73d2c1`. Join the 32 member
run-create responses to Stage executions, allocations and both execution
reports by their existing identities. All 32 have one check attempt and
completed release. There were 26 successes, one separate failure after three
model calls (seeded 13), and five interrupted with `worker_unavailable`.
The second Planner tool record in those five is telemetry export. Each
has one failed a2a.invoke, zero Worker model calls, a local error span and
only allocation_stop in the retained Runtime summary.

Run and instance IDs below are unique final eight characters in this set.
Time is the Planner report start in Moscow. The last column gives the paired
successful first attempt and its Worker model calls.

| Case and arm | Run | Runtime | Start | Worker span ms | Pair, calls |
| --- | --- | --- | --- | ---: | --- |
| 3 seeded | cd677296 | acaef7f1 | 13:16:49.863 | 12.554 | 8843b930, 7 |
| 7 seeded | 00079a70 | 9de6b8c0 | 13:16:50.813 | 9.422 | 462910a7, 8 |
| 11 seeded | 9b3edab7 | 9de6b8c0 | 13:17:04.852 | 6.870 | 1dd3bf0d, 8 |
| 12 free | 10302e40 | acaef7f1 | 13:17:05.852 | 8.781 | 648d8061, 8 |
| 15 free | fe7596b0 | 9de6b8c0 | 13:17:24.785 | 7.060 | 439fee03, 8 |

Count the same instance's Planner intervals containing each Planner start
(start inclusive, finish exclusive, including itself). On the two gw-home
instances there were 0/18 such interruptions at overlap 1–7 and 5/5 at 8.
The other nine attempts ran elsewhere. Allocation creation order differs
from dispatch order. These durations precede the first 100 ms GetTask poll.
There is no historical SendMessage receipt, transport status or connection
counter. Actual acceptance and the individual causes remain unknown.
The paired successes used separate Runs. No assignment was replayed.

## Disposable reproduction

Base `518e19de96ef6555ece6d0d0d0bf2b4f79f81e21` has the same A2A invoker,
channel owner, TLS listener and routing code as the deployment. The real
Server, Scheduler, PostgreSQL and one eight-slot Python Runtime ran the
placement-probe fixture with a local deterministic process, no model, fixed
model admission 1, tool admission 8 and interrupted → fail. A barrier held
each uniquely marked input until every Run had reached it or terminated.
The test closed its idle health connection before submitting any work.

| Inputs | Attempts | Overlapping receipts | Isolated results | Interruptions | User cancellations | Released | Free slots after drain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1 | 0 | 0 | 1 | 8 |
| 4 | 4 | 4 | 4 | 0 | 0 | 4 | 8 |
| 8 | 8 | 7 | 7 | 1 | 0 | 8 | 8 |

The eighth input interrupted with worker_unavailable before reaching the
fixture. The first seven finished once. An earlier invalid fixture expected
a direct argument instead of reading its input list. Its thirteen tool
failures were discarded as fixture errors before these measurements.

A second diagnostic run repeated the same three rows. Temporary counters at
the listener refusal and gateway SendMessage entry showed one pre-handshake
refusal at eight occupied connections and twelve gateway entries for thirteen
attempts. A different input lost delivery. No instrumentation was retained.
The Server's separate lifecycle connection plus eight invocation-local channel
owners require nine connections to the same eight-connection listener. The
first demonstrated loss is listener admission, before tenant lookup or execution.
The eight-slot change made this reachable with ordinary allocations. This
explains the reproduction and is consistent with the historical overlap.

Follow-up V487-021 should share the existing bounded HTTP/2 transport for
overlapping invocations of the same principal and endpoint, retaining separate
task identities, deadlines and cancellation. Increasing unauthenticated
admission or retrying sends would change separate guarantees. Revisit this
diagnosis if new failures occur without listener saturation or after acceptance.
