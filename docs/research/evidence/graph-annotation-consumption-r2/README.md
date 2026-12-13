# R2 evidence inventory

Campaign2026-11-29, completed2026-11-30MSK, V511-003. Existing demo only;
deployed source676a42db2bc46a0cff1cfeb4b375caace5f11955, unchanged model/debug,
maxInFlight8. Later source-main merges are not attributed to measured Runs.

- `summary.json`: all48 outcomes,root usage/price once,source judgments,
  paired/native conclusions and preserved descriptive R1 comparison.
- `observations.json`: measured search behavior,residual defects,review limits
  and proposed next Evals. `tool-observations.json` includes103grep calls and
  safe model/tool capture counts;no reasoning payloads.
- `reports/`:47 exact published reports. The48th expected member failed with
  worker_output_limit_exceeded;its absence is retained in summary/native views.
- `i1/`, `m1/`:24attributed reviews each,their freeze hashes,masked packet
  aliases,explicit source decisions and finished/current native views. The
  curator/source reviewer is the same agent;masking is partial,not independent
  human review. Unparsed format failures are not rescued.
- `pins.json`, `pre-dispatch.json`, `operational-readiness.json`: new immutable
  plans,input/source/private-truth/scorer hashes and final readiness after a
  same-source Runtime recovery. Original I1 manifest hash remains preserved.
- `deployment.json`, `release-attestation.json`, `actual-tool-schema-proof.json`,
  `development-proof.json`: deployment and pre-series tool/debug proof.
- `release-ready.json`: historical queue handoff after both series settled;
  its pending-analysis text describes that instant,not the final native state.
- `history-before.json`, `history-after.json`, `history-verification.json`:11
  full historical experiment member projections unchanged,including R1.
- `html-qa.json`, `catalog-qa.json`, `html-preservation.json`,
  `delivery-final.json`: local links/layout/external-request checks,unchanged
  original source/catalog records and unrelated aggregate-report sections,
  portable archive CRC/hash. Actual final merge hash is recorded outside the
  archive in the external `delivery.json` and operational `CONTINUE.json`.
- `checksums.json`:SHA256 inventory excluding itself. Credentials,private API
  helpers and unbounded model/SDK payloads are not part of this export.

The original R1 forensic projection remains at
`tasks/evidence/v511-003-r1-trace-forensics-20261129.json`;no old selected result
or byte of its published report is rewritten here.
