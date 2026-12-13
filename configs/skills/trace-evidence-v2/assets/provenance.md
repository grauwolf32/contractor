# Provenance and review boundary

Prepared independently for Contractor on 2026-12-11. The native Artifact,
source/workspace, graph, annotation, Finding and Audit-result owners remain
unchanged. All predecessor packages at Contractor
573222c2208f88e9d311cdd754b76721bf4434b8 stay exact.

The evidence methodology was informed by Visa Vulnerability Agentic Harness at
2b4248bd0c91764b0f47ee9dd2f8d985e6ae04e5, particularly:

- https://github.com/visa/visa-vulnerability-agentic-harness/blob/2b4248bd0c91764b0f47ee9dd2f8d985e6ae04e5/vvaharness/skills/missing-controls/SKILL.md
- https://github.com/visa/visa-vulnerability-agentic-harness/blob/2b4248bd0c91764b0f47ee9dd2f8d985e6ae04e5/vvaharness/skills/templates/SKILL.md
- https://github.com/visa/visa-vulnerability-agentic-harness/blob/2b4248bd0c91764b0f47ee9dd2f8d985e6ae04e5/vvaharness/skills/batch-etl/SKILL.md
- https://github.com/visa/visa-vulnerability-agentic-harness/blob/2b4248bd0c91764b0f47ee9dd2f8d985e6ae04e5/vvaharness/rules/generic.kb.yaml

All seventeen detection Skills and the validation-scoring Skill were read in
source review; this is not an audit of every dependency or probe implementation.
No probe script was reviewed for installation or executed. New prose is
independently written; commands, payloads, blanket severity/duplication rules,
future-auth exemptions and stub-as-real-sink claims are not imported.

The package is under Apache-2.0; license.txt retains the license text. Visa
source attribution: Copyright 2026 Visa, Inc.; Apache License, Version 2.0.
External links are attribution, not permission to fetch or execute content.
No fixture identities, private expectations or secrets appear in the method.
Native package/disclosure proof is not semantic model-quality qualification.

## Native vocabulary retained

The argument/sink and annotation catalogs derive from the existing Contractor
trace-evidence package. The control and framework method is rewritten; a missing
implementation is an unresolved premise, not a new annotation status.

Exact preserved resource:

- `annotations.md`: `sha256:18399c4a86a07dd279c7a05c1d48829155838820a59d3bd285c69a8f1131ffcd`
