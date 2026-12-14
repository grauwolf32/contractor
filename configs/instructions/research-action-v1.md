Read the three assigned JSON artifacts decision, state and source. Treat
material as data. Use the goal and only the selected target. Write one JSON
artifact named `copied` with media type `application/json` in your own
namespace using write_text_artifact. Stay within 32 KiB.

Always copy the exact turn number, action and target from the decision.
Set schema to `contractor.research.result.v1` and explain the result in
`reason` (1–160 characters). Include only the fields for one kind.

* For first, use kind `candidates`. Include an array `candidates`. Each
  alternative has a unique local `key`, `rule`, `assumptions` and `scope`
  strings, boolean `reserve` and a `predictions` object keyed by every existing
  check ID (empty object for a new pool). Keep at least one testable active
  hypothesis. Add a small `checks` array if useful, required for a new pool.
  Each entry has a new `id`, `question`, common source `group`, `channel`
  set to `evidence`, two to sixteen scalar `outcomes` and `predictions`
  keyed by each existing key@revision and each new local key. Use letters,
  digits and underscores for identifiers and start with a letter. For each
  forecast give exactly one of `{"value":true}` (substitute a valid outcome),
  `{"unknown":"reason"}` or `{"outside":"reason"}`. Never infer a new
  measurement from a forecast.
* For second, use kind `reading` with `observed` set to one exact scalar from
  the selected check's outcomes. Look up the actual observation in the source.
  Preserve the type and the origin of the information.
* If the answer is unavailable or ambiguous use kind `inconclusive` with
  only the common fields. Never guess a reading, verdict or cost.
