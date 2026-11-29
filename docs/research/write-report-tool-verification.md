# One-argument report authoring

V505-002, user request2026-11-29. `write_report(text)` is explicitly selected
from text-artifacts@1. Runtime fixes the destination to the Worker namespace’s
report binding and fixes text/markdown. It delegates to the existing UTF-8
authoring implementation,including the1MiB byte bound,Runtime-owned CAS
bases,allocation authority/fencing,bounded lost-reply reconciliation,redaction
and exact returned/observed references. It records one write_report tool call.

The native declaration accepts only required text. Extra destination,media-type
and revision arguments are rejected at the existing model boundary. Generic
write_text_artifact retains callers that author other bindings/formats.
No public API field,database entity,migration or new publication backend is added.
Go/Python document-only recovery selection and shared descriptors agree.

## Verification

80focused tests and the full Runtime suite passed:6857passed,136declared skips.
Compaction’s623selected cases passed. Full touched Go packages,lint and shipped
root-catalog CLI validation passed. The real Server+Runtime tracing process
obtained its required report via write_report; a second allocation still used
generic authoring,covering ordinary result publication and clean reuse.
Full wire verification passed445fixtures/494Go/313Python shared tests; one
optional disk-heavy test skipped and is not passing coverage. The owned
disposable database was dropped after all connections closed.

The first Runtime run selected unsupported host ffuf2.1.0-dev and failed17
scanner cases;the full rerun with the existing provisioned ffuf2.3.0 passed.
Scanner code was unchanged. A missing Stage-timeout fixture reader was an
independent pre-existing gate defect,fixed and recorded underV505-005.

## Release-owner handoff

The new tool requires both the Server descriptor and Runtime implementation.
The user assigned the common merge/deployment work to another clone. This lane
does not introduce a competing binary release or publish unsupported@4
identities into the active demo catalog. The current R10 comparison remains
on its original sources and tools. New immutable callers are ready under
configs/evals/trace-annotations:eval_trace_analyst@4,
eval-trace-annotations@4 and instructions/eval-trace-report-v4.md.

After the owner integrates this source,validate/lock the union catalog with
the new Server,append only those three new identities,and verify all four
existing Runtime owners advertise write_report. Keep the configured model and
source/Skill pins. Verify debug delivery with a separately accounted short
source/report probe,then run the eight-member functional pilot:all four R10
source targets,two repeats each,max concurrency8. Use a task-owned ordinary
Project with kind=project for this functional pilot: the R10 Workflow Eval
Project has kind=evaluation and Finding intake rejects it. A caller that
includes fact/finding must have the corresponding execution context; changing
a model parameter cannot grant that authority. The revised private pilot-plan-v2
records this prerequisite without altering the earlier undispatched plan. Save all outputs,errors,
traces,usage/cost and release evidence. A success requires the three required
exports and the exact report binding;this is a functional delivery check,not
an independent annotation-quality comparison. No default is promoted here.

[Verification evidence](../../tasks/evidence/v505-002-report-tool-verification.json)
retains exact checks and the proposed private pilot-plan digest.
