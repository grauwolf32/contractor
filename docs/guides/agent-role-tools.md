# How to choose tools for an agent

Start with the decision. For a reader checking a timetable, name the exact
input `schedule`. Select `run-artifacts@1/read_artifact`. This grants both
`read_input(name="schedule")` for the assignment and
`read_artifact(namespace="inputs", name="source")` for a current binding.
Only the second reader takes a namespace. A page with a `nextOffset` still has
more text. Copy that offset and any `nextLineOffset` into the next call.

## Reproduce the comparison

From `runtime/` run
`uv run python -m pytest -qs -o addopts="" tests/test_agent_role_tools.py`.
The [fixture](../../runtime/tests/test_agent_role_tools.py) runs ADK against
scripted replies and a local MCP stub. It serializes just the UTF-8 compact
JSON `tools` array of the first Gateway request, counting descriptions with
identical text. It prints names, argument keys, unmet requirements and counts
without printing descriptions, supplied values or connection details.

| Role in this fixture | Who supplies the menu | Functions | Bytes |
| --- | --- | ---: | ---: |
| Reader | AgentTemplate with one reading grant | 2 | 2,324 |
| Incomplete reader | A Skill alone supplies discovery and loading | 3 | 1,516 |
| Worker | Both readers, text writer, Skill loaders and selected MCP lookup | 7 | 5,534 |
| Planner | Server supplies only `finish` for this minimal invocation | 1 | 170 |
| Action selector | Pinned decision menu expands to three choices and stop | 4 | 1,144 |

No descriptions were identical within a role. Counts depend on the fixture,
SDK and schemas. These are declaration bytes. They do not measure tokens,
actual provider usage or a model's ability to distinguish similar names.

## Decide what to remove

1. List the required operations first. The incomplete reader loads an instruction
   and its reference that mention `read_input`. That function is absent. Add the
   reader grant or assign the work elsewhere. Use a Skill for a procedure that
   has to be taught, with a named reference for occasional detail.
2. Keep an exact MCP selection for the main Worker. `docs-lookup-history` is
   advertised by this stub but unselected. The malformed nested lookup returns
   `invalid_arguments` without dispatch. Removing the extra key sends one
   request. Never retry a write with an unknown outcome as a schema repair.
3. Distinguish an unavailable function, a denied reserved note and an incomplete
   page. Reserved material returns `artifact_access_denied`. Retrying page two
   cannot change authority. In the successful path the two pages reassemble the
   assigned bytes. A successful lookup has a separate structured result.
4. Choose the actor before adding tools. A Planner receives its own operations
   and any allowed Memory subset. An isolated selector receives its approved
   menu and may receive permitted readers. Neither inherits Worker MCP access.
   Remove the writer for a pure reading role. Compare actual choice errors on
   repeated controlled trials before making a broader menu the default.

## Choosing a named-reader version

Use the [successor list](../../scripts/agent_instruction_successors.json)
to select the version corresponding to the original behavior. The listed
old identities still contain obsolete cursor guidance. They remain pinned
for earlier consumers. The optional profile hypothesis-source-cycle@6
uses the named reader with generator Workflow version 7. It does not change
the adopted profile or any existing Audit selection.
Run `python3 scripts/check_agent_instructions.py --root configs` when adding
instructions, Skills, templates or workflows. Catalog lock validation owns
the immutability of retained historical resources.
