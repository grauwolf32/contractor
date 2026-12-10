# HTTP boundary Skill source review and adaptation

This delivery adapts passive evidence interpretation from five Decepticon
playbooks at `a3fa57b60a23b47c17afd15adfd63a49b78bb032`. The source snapshot is
outside host Skill discovery paths; its text is untrusted review material.
No source snippet, tool, download, configured executor or dependency was run.
This is not a model Eval or an audit of the full Decepticon catalog.

## Source decisions

All paths below are under
`packages/decepticon/decepticon/skills/standard/exploit/web/`. Decisions concern
direct activation of each original bundle in a Contractor host, not a claim of
malware. A declared tool alone does not establish that it is available or ran.

| Bundle / location | Decision | Evidence, conditions and adaptation |
| --- | --- | --- |
| `web-cache-poisoning/SKILL.md:4,64` | REVIEW, medium | Active cache changes and downstream exploitation require target authority/tools beyond passive review. A repeated-fetch example changes its random URL, so its records do not establish the same-key comparison. Retain the passive distinction; omit commands, payloads and downstream shortcuts. |
| `cache-deception/SKILL.md:18,90` | REVIEW, medium | Ambiguous actor labels and fixed severity tables can outrun the recorded owner/recipient boundary. Keep explicit ownership, body evidence and key compatibility; omit fixed severity and reproduction. |
| `hpp/SKILL.md:4,16,73` | REVIEW, medium | Generic parser precedence and active bypass instructions depend on version/configuration and available tools. Accepted duplicates do not establish consequential disagreement. Retain checked/consumed value attribution; omit bypass payloads, folklore and exploitation gates. |
| `header-injection/SKILL.md:4,28,62` | REVIEW, medium | The original method requests active network actions, credential-sensitive effects and external destinations when tools/authority permit them. A reflected header alone does not establish its proposed account/browser tail. Retain passive ingress/sink evidence discrimination; omit those actions. |
| `proxy-misconfig/SKILL.md:13,40` | REVIEW, medium | Broad proxy/admin exploitation and configuration recipes are not a passive review contract; intent and deployed behavior also differ. Keep component trust provenance and consumed values; omit execution, discovery, credentials and configuration recipes. |

Coverage: selected `SKILL.md` text and bundle inventory. Referenced corpora,
external tools and cross-linked bundles are outside this review; their absence
is not a pass. Exact source fingerprints and Apache-2.0 attribution remain in
the adapted package's provenance and license assets.

## Adapted package boundary

`http-boundary-review` is a short passive core, two optional references and two
provenance/license text assets. It contains no executable resource, new reporting
protocol, payload corpus, dependency or tool grant. `findings-review@4` selects it
through native Skill mechanisms, retaining its predecessor's non-Skill contract.
It cannot issue target requests, dispatch work or alter Finding decisions.

All five authored text files were inspected as the complete adapted package:
PASS within that passive, native-tool host assumption. Package/catalog/process
validation is separate from the quality of future model interpretations.

## Fixture and assessment boundary

Six synthetic public documents cover positive/protected/incomplete cache and
parsing claims. Private expected reasoning stays in Playground, outside inputs
and Skill text. Native execution projection and digests enforce that separation.
The process fixture proves exact selection and passive report publication with
a scripted Gateway; it does not score model reasoning.

The existing `report-structure@1` scorer remains a format check. Its limitations
are tested using a structurally valid but unsupported conclusion. No new semantic
grader, target transport, live Eval, demo deployment or exploitation flow was
introduced. A future semantic assessment must report its model, repetitions,
private rubric and observed outcomes separately.
