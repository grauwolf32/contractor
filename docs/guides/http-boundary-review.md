# Review recorded HTTP/cache claims

`findings-review@4` is an opt-in passive successor to `findings-review@3`.
It selects `findings_analyst@3`, retaining the existing collection inventory,
Artifact readers, report output, Memory, model policies and transition budgets.
The new `http-boundary-review` Skill supplies two optional references:

- `cache-evidence.md`: effective key/variant compatibility, actual recipients,
  private ownership, retained bodies, correlation and counterevidence.
- `parsing-evidence.md`: component interpretations, checked versus consumed
  value, actual effect and incomplete/normalized observations.

The existing chaining Skill remains selected. This caller has no HTTP, scanner,
execution, finding-mutation or dispatch tools. It cannot reproduce an exploit
or turn a report into a Finding decision.

## Inputs and result

The required `findings` input is the ordinary immutable finding collection. The
optional `material` input accepts a text/JSON document; `materials` accepts the
ordinary exact material set. Source code is not required. Supporting source or
configuration can explain a premise, without proving deployed behavior.

Create an ordinary Project Run using the existing API and exact selected refs:

```json
{
  "workflow": "findings-review@4",
  "artifacts": {
    "findings": {"namespace": "selected", "name": "collection", "revision": "<exact-revision>"},
    "material": {"namespace": "observations", "name": "http-records", "revision": "<exact-revision>"}
  }
}
```

The output is the existing Markdown `report`. It retains receipt and evidence
citations, distinguishes supported recorded facts, counterevidence and missing
data, and limits conclusions to the supplied conditions. Shared paths, `HIT`,
HTTP 200, reflected text or generic parser folklore are not sufficient proof.
Missing bodies or correlation remain gaps; the reviewer does not create traffic
to fill them. It does not update verification, severity or registry identities.

## Fixtures and verification limits

`security-playground/evals/fixtures/http-boundary-review-v1` contains six synthetic
evidence-only cases: cache and parsing each have a positive, protected and
incomplete example. Private semantic rubrics stay outside agent inputs. These
are records to review, not live vulnerable applications. The process test uses
exact copies of the six public JSON files under `tests/e2e/testdata/`.

The existing portable `report-structure@1` scorer checks formatting only. It can
accept an incorrect interpretation; the fixture tests demonstrate that limit.
Semantic quality requires a separately recorded assessment against the private
rubrics. Package, catalog and scripted-Gateway checks do not prove improvement
or live verification.

See the [source review](../research/http-boundary-review-20261210/README.md).
Existing published Skills and caller versions remain byte-for-byte unchanged.
