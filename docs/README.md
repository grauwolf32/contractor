# Documentation

Contractor is an Application Security orchestration platform. Workflows define
extensible checks and supporting analyses; Audits coordinate them into assessments.

| Start here | Contents |
| --- | --- |
| [Deployment](deployment.md) | Install, configure and run Server, Runtime, UI and their dependencies |
| [User guides](guides/README.md) | CLI, Projects, Audits, artifacts and Skills |
| [Development](development.md) | Dependencies, building the CLI and local checks |
| [Specification](spec/README.md) | Reference specification by domain: contracts, limits, error codes, failure model, entity lifecycle and UI journeys |
| [Architecture](#architecture) | System views, database relationships and the shipped catalog |
| [Testing](testing/README.md) | Deterministic checks, integration gates and live-model evaluations |

The [configuration catalog](../configs/README.md) lists shipped Workflows and
policies. [Operations](operations/README.md) contains focused references used by
the deployment guide.

[Proposals](proposals/) contain designs and decisions for unfinished or partly
delivered capabilities. Their status is stated in each document; task files own
delivery status. For example, the [pentest Audit design](proposals/0033-autonomous-pentest-audits.md)
contains historical design and a revised delivery plan; its implemented parts
are specified by their owning contracts. [Project sitemap](proposals/0042-live-project-sitemap.md)
is partially implemented, with its first-slice release gate still pending.
The [common Audit hypothesis model](proposals/0050-audit-common-hypothesis-model.md)
revises the superseded research-only [proposal 0045](proposals/0045-audit-hypothesis-search.md).
The [Runtime Planner and recovery proposal](proposals/0058-runtime-planner-and-recovery.md)
builds on the completed multi-allocation Runtime and separates Planner relocation
from checkpoint recovery, with proposed boundaries, diagrams and open decisions.
The [agent delegation proposal](proposals/0072-agent-delegation-and-resume.md)
explains when a helper can share a Worker allocation and what it would take
to resume a conversation after the Scheduler releases that allocation.
The [Worker conversation checkpoint proposal](proposals/0073-worker-conversation-checkpoints.md)
describes on-demand encrypted snapshots, waiting for human input, resuming
on a new allocation and sharing context across independent agent branches.
The [agent mechanisms proposal](proposals/0074-agent-mechanisms.md)
compares tool selection, Memory, materials and control transfer across
Workers and Runs, with a plan for testing which information reaches each reader.
The [Finding validation and retest proposal](proposals/0059-finding-validation-and-retest.md)
plans source findings checked against a live target and retested after a fix,
with independent evidence and ordinary Run execution.
The [hypothesis-centered Audit proposal](proposals/0060-hypothesis-centered-audit-structure.md)
describes goals as research roles, information and checking tasks, optional
attack-path projections and bounded ranking over the existing execution model.
The [research context quality proposal](proposals/0061-research-context-quality.md)
uses synthetic-cycle results to propose evidence-aware context, scoped memory
reuse and targeted reassessment, starting with a controlled comparison against
simple loops and improved instructions.
The [research cycle architecture](proposals/0067-research-cycle.md#опорная-архитектура)
maps the path from evidence and competing hypotheses to a supported conclusion
or abstention. It defines the roles of Server, Workers and Skills and identifies
which decisions vary by strategy. See the [current Simple and Adaptive Workflows](proposals/0067-research-cycle.md#simple-и-adaptive-на-общих-компонентах)
and the [technical plan for parallel Workers](proposals/0068-parallel-research-workers.md).
The [model settings proposal](proposals/0070-model-concurrency.md) describes
how Projects could select a model and share its capacity across active Run steps.
The [Workflow calls and Server operations proposal](proposals/0071-workflow-calls-and-server-operations.md)
traces how a Worker could select an action, supply its arguments and recover
after an interrupted handoff.

Accepted contracts belong in the specification; implementation status belongs
in [task files](../tasks/) governed by [tasks/index.yml](../tasks/index.yml).

## Architecture

- [System overview and component views](spec/overview.md#architecture-views)
- [LikeC4 model](spec/artitecture.likec4)
- [PostgreSQL tables and relationships](spec/database-erd.html)
- [Audit and Workflow dependencies](spec/audit-workflow-dependencies.html)

## Local archive

Dated reports, study evidence, design notes, superseded plans and historical
records live under `.local/docs/` on the originating checkout. That directory
is ignored by Git. Older task references use the paths from their original
revision. For example, look up `docs/research/` in `.local/docs/research/`.
Release builds, deployment and the deterministic gate use the tracked files.
