# Session-write and authorization timeline

Contractor adaptation of Decepticon cookie-audit and race-condition methodology.

For the relevant endpoints, identify which state is read, written, committed,
rotated or cleared, and when the security decision and sensitive effect occur.
Record the execution context and evidence for the ordering. An in-memory
assignment before a password check may still be committed only after the
request; do not assume another request can observe it.

| Endpoint/action | Read/write or consume | Visible-to-another-request point | Decision/effect order | Evidence or open premise |
| --- | --- | --- | --- | --- |
| Controlled login | Session identity/assurance | Depends on the actual session store/commit | Compare with password/MFA verdict | Exact source, server trace or explicitly inferred |
| Protected reader | Same state and account | Actual shared/session binding | Identify authorization before use | Relevant request and policy evidence |

Client latency, a slow password hash or two nearby response timestamps do not
establish internal visibility or a race window. Distinguish measured timing
from inferred ordering, and retain locks, transactions, deferred session saves
and immutable per-request snapshots as relevant counterevidence.

For a proposed race, state the intermediate state the second operation must
see, how both operations share it, and why that state would violate the intended
policy. Session rotation, one-time consumption, a different tenant or separate
cookie jars can break the join. Keep each trial's fresh initial state explicit.

Use existing source/captures to answer the ordering question when possible.
If active concurrency is needed but unavailable, report the hypothesis and the
specific missing check. This reference neither supplies a scheduler nor grants
parallel traffic or test-state mutation authority.
