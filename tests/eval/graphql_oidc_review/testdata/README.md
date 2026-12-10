# Synthetic API and identity evidence

Each public JSON file is a self-contained synthetic evidence document. Only
individual `public/case-*.json` files may become model inputs. They contain no
live endpoint, token, executable query or request. Source is deliberately absent.

The evaluator-only manifest pins each public record and separate private
expectation by SHA-256. Private files describe a narrow recorded claim, decisive
observation IDs, reasoning and limits. Never upload the manifest, this index or
the private directory as review material. The marker
`PRIVATE-GRAPHQL-OIDC-REVIEW-RUBRIC` detects accidental expectation disclosure.

| Family | Supported | Protected | Incomplete |
| --- | --- | --- | --- |
| GraphQL field policy | case-01 | case-02 | case-03 |
| OIDC audience binding | case-04 | case-05 | case-06 |
| Account linking | case-07 | case-08 | case-09 |

The first family preserves a protected field amid a sibling error versus an
explicit field denial and a schema-only incomplete response. The second keeps
trusted foreign-audience acceptance/session effects separate from rejection
and an unverified claim plus redirect. The third contrasts a stored link and
resulting session with an ownership rejection and an email/callback display.
All identities, policies and effects are invented for these documents.

The Go fixtures check exact bytes, independent expectations, attributable
observations and meaningful control differences. Process tests use the public
records to prove native Skill disclosure and report publication. They contain
no semantic grader and establish no model quality or live-target outcome.
