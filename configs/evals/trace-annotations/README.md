# Trace annotation comparison

V505-001 / R10 is an opt-in comparison using the existing tracing tools and
artifact/workspace owners. Baseline preserves workspace_taint_analyst1
instructions and trace Skill. Candidate has dedicated bounded tool instructions
and the separately named trace-evidence Skill; stock identities remain exact.
Both select identical tools and model/sampling,64model/128tool/2Mtoken policy,
Stage3600seconds and one attempt,with terminal summarizers disabled and no
Stage retry or summary escalation.
These bounds/wrappers differ from the stock Workflow; a measured difference
estimates this controlled instruction/Skill bundle,not production default rates.

Both expose the ordinary report and exact auto-exported workspace state/diff as
required Workflow outputs,so collection does not treat internal Stage bindings
as public slots. No new backend or output assembler is introduced. Source ZIPs
contain only selected Playground source,with hidden expectations outside them.
