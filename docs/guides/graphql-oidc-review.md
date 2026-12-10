# Review recorded GraphQL and federated identity claims

`findings-review@5` selects `findings_analyst@4` for passive review of an exact
Finding collection and optional supporting observations. It preserves the
`@4` tools, Memory, model policies, budgets, outputs and transitions, adding
two native Skills alongside the existing chaining and HTTP boundary methods:

| Skill | Question | Optional references |
| --- | --- | --- |
| `graphql-policy-review` | Does the recorded operation actually cross the supplied actor/object/field policy? | `authorization.md`, `response-semantics.md` |
| `auth-v3` | Which identity, issuer, client, session or account link did the recorded flow actually accept? | `oidc-bindings.md`, `account-linking.md`, plus the two preserved session references |

The caller reads retained observations and writes the ordinary Markdown report.
It has no HTTP, browser, scanner, execution, finding-mutation or dispatch tools.
The new Skill core keeps inherited session advice within this passive scope.
Published `auth-v2`, its active callers and earlier reviewer versions retain
their exact content. These additions do not change a default Workflow selection.

## Select evidence

Use the ordinary Project Run API with the immutable `findings` collection and
exact Artifact revisions. Optional `material` accepts a text/JSON document;
`materials` accepts the ordinary exact material set. Source code is optional
supporting context, not a substitute for observed deployment behavior.

```json
{
  "workflow": "findings-review@5",
  "artifacts": {
    "findings": {"namespace": "selected", "name": "collection", "revision": "<exact-revision>"},
    "material": {"namespace": "observations", "name": "api-identity", "revision": "<exact-revision>"}
  }
}
```

For GraphQL, include the expected policy, principal/tenant, selected operation,
resource ownership and correlated data/errors or retained state effect. Keep
partial responses, response paths and capture completeness visible. Schema
visibility, HTTP 200 or an error on one sibling field does not settle another
field's authorization. The method follows the distinction between business
authorization and response semantics in the official
[authorization](https://graphql.org/learn/authorization/) and
[response](https://graphql.org/learn/response/) guidance.

For federation, include component role and credential kind, selected provider
and client, redacted validation observations, initiating session/approval and
the actual accepted local identity or stored link. ID-token validation depends
on the selected client and issuer; apply the actual flow/profile rather than
assuming every optional claim is mandatory. Email equality, decoded claims or
a callback redirect alone do not prove an unauthorized link. The references
are independently authored from [OIDC Core](https://openid.net/specs/openid-connect-core-1_0.html),
[OAuth Security BCP](https://www.rfc-editor.org/rfc/rfc9700.html),
[PKCE](https://www.rfc-editor.org/rfc/rfc7636.html) and
[issuer identification](https://www.rfc-editor.org/rfc/rfc9207.html).

Supply opaque credential references and minimal redacted summaries. Raw tokens,
codes, passwords and cookie jars do not belong in the selected document or report.
Missing policy, correlation, trusted validation or actual effect remains an
explicit gap; the reviewer does not initiate a request to fill it.

## Report and verification limits

The existing `report` output preserves collection receipts and exact evidence
citations, distinguishes supported recorded facts from scoped counterevidence,
and names missing conditions. It does not update Finding revisions, severity,
verification or Hypotheses. A protected sample describes its supplied conditions;
it does not establish safety across all resolvers, providers or lifecycle paths.

The nine synthetic records under
`tests/eval/graphql_oidc_review/testdata/public` cover GraphQL, OIDC audience
binding and account linking, each with a supported, protected and incomplete
example. Separate `private` files contain evaluator expectations and decisive
observation IDs. Neither these files nor the evaluator manifest is uploaded to
Runtime. These are evidence documents, not vulnerable applications or executable
requests; this change adds nothing to security-playground.

Native tests validate package resources, exact caller contracts and fixture
pins. A real Server/Runtime process test loads both Skill cores and all four
new references, reads all nine public records and publishes reports without
changing the original Finding. Its scripted Gateway checks disclosure and
Artifact plumbing, not semantic interpretation. No live-model quality result,
benchmark score or deployment is claimed.
