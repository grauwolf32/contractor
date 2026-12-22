# Contractor

Contractor is an **application security orchestration platform**. Teams use it
to run AI-assisted checks, review possible issues against the evidence, and
compare different versions of a check on the same cases.

[Get started](#get-started) · [Analytics](#analytics) · [How it works](#how-it-works) · [Architecture](#architecture) · [Documentation](#documentation)

## Get started

### From source

On Linux or macOS, follow the [development setup](docs/development.md)
to install dependencies and build the CLI. Use the
[local walkthrough](docs/guides/local-stack.md) to start the Server and a
Runtime Agent, run your first Workflow and
[open the UI](docs/guides/local-stack.md#start-the-browser-ui)
at `http://127.0.0.1:4173`.

### Linux x86_64 package

For a fresh installation, check that the latest
[GitHub release](https://github.com/grauwolf32/contractor/releases)
includes `install.sh`. Run the following in an empty directory as a regular
user on a glibc-based distribution such as Ubuntu 24.04.

```bash
curl -fsSLO https://github.com/grauwolf32/contractor/releases/latest/download/install.sh && bash install.sh
```

The [Linux package](docs/deployment.md#local-linux-package) starts a private
PostgreSQL database, the Server and one Runtime Agent. Set the local admin
password when prompted. The API listens on `http://127.0.0.1:8080`. Press
Ctrl-C to stop and run `./contractor/start.sh` to restart. Install the
[UI](ui/README.md) and [model gateway](docs/deployment.md#llm-gateway) separately.

## Analytics

The screenshots below use sample data. Select an image to open it at full size.

### Projects

The **Portfolio overview** shows which projects need attention. Invoice Lab
has the most issues awaiting review, while Customer Portal has the oldest.
You can inspect the latest check, open a report or copy a team brief.

[![Projects portfolio showing eight projects, six that need attention and three recent reports](docs/assets/analytics-projects.png)](docs/assets/analytics-projects.png)

### Issues

**Review analytics** shows how long decisions take and where analysts changed
the suggested severity. Of the 70 decisions shown here, 6 were duplicates.
Excluding them gives a confirmation rate of 68.8% (44 of 64).

[![Issues review analytics with daily arrivals and decisions, severity changes and the age of the open backlog](docs/assets/analytics-issues.png)](docs/assets/analytics-issues.png)

### Evals

The **Leaderboard** compares Workflow or Audit variants on the same cases.
Here, `doc-review@4` passed three more cases than its baseline and cost 17.4%
less per pass. Open the paired results to see which cases improved or regressed.
[Learn how to set up an experiment](docs/guides/evals.md).

[![Evals leaderboard comparing six variants by pass rate and cost, with gains and regressions for the selected variant](docs/assets/analytics-evals.png)](docs/assets/analytics-evals.png)

## How it works

A **Project** stores revisions of source files, API specifications and other
materials. A **Workflow** defines the stages, inputs, outputs and
transitions for one check or supporting analysis. A **Run** executes one
version of a Workflow. You can run Workflows independently to review source
code, trace data flows, analyze HTTP traffic captured in Caido, generate
OpenAPI or LikeC4 documents, or
[compare and merge document revisions](docs/guides/project-workflows.md#merge-independent-document-edits).
Extend the [catalog](configs/README.md) with versioned Workflows, agent
templates, policies and Skills.

An [**Audit**](docs/guides/audits.md), shown as a **Check** in the UI,
coordinates Runs within a Project against a shared baseline and scope.
Its versioned **AuditProfile** selects the Workflows and assessment rules.
For example, an API review can pin a source snapshot and an OpenAPI document,
track coverage by operation, and collect evidence for each possible issue.
Reviewers can inspect the evidence and see unresolved gaps in the
[Audit report](docs/spec/audits/review-and-reports.md#reports).

[![An Audit coordinates Runs against shared inputs and scope, then collects evidence for review and reporting](docs/assets/audit-workflows.png)](docs/assets/audit-workflows.png)

## Architecture

The Go Server schedules each Stage. A Stage either runs a Server operation or
uses a Planner to coordinate Workers. Python Runtime Agents host Workers and
the model loops for the Streamline and Router [Planner strategies](docs/spec/execution/planners.md#strategies).
Each Agent advertises one to four allocation slots and communicates with
the Server over mutual TLS.

The [single-host setup](docs/deployment.md) uses PostgreSQL for metadata and,
by default, artifact payloads. A filesystem backend can store the payloads
instead. Model calls use an external OpenAI-compatible gateway. Node serves the
optional React UI, and the browser calls the Server API directly.

[![Server, PostgreSQL, Runtime Agents, model gateway and browser UI with their communication paths](docs/assets/architecture-overview.png)](docs/assets/architecture-overview.png)

Open the [LikeC4 model](docs/spec/artitecture.likec4) with
`likec4 start docs/spec`. Start at **System Context** or use the
[guide to the nine sections](docs/spec/overview.md#architecture-views)
to trace a Run from [input selection](docs/spec/execution/runs.md#run-creation-transaction-and-snapshot)
through [Stage completion and recovery](docs/spec/overview.md#stage-completion).
`make verify-architecture` validates the model.

## Documentation

[User guides](docs/guides/README.md) · [CLI](docs/guides/cli.md) ·
[Configuration catalog](configs/README.md) · [Specification](docs/spec/README.md) ·
[Testing](docs/testing/README.md) · [All documentation](docs/README.md)

## Taskline

Use the repository's [Taskline skill](.agents/skills/manage-project-tasks/SKILL.md) with
[Contractor conventions](.agents/skills/manage-project-tasks/references/versioned.md).
Run `make tasks-active`, `make tasks-ready` or `make tasks-stats` to inspect linked
worktrees and `make tasks-explain ID=V587-001` to inspect a task. `make tasks-check`
validates the tracker and generated backlog. After manual edits run `make tasks-backlog`.

For writes, use the locked Runtime Python environment and a filled
[Contractor template](tasks/templates/). From the repository root run
`runtime/.venv/bin/python .agents/skills/manage-project-tasks/scripts/taskctl.py --help`.
See the [command guide](.agents/skills/manage-project-tasks/references/commands.md) for
claims, checkpoints, handoff and completion evidence. Follow [AGENTS.md](AGENTS.md)
for test scope and delivery.

## Repository map

| Path | Contents |
| --- | --- |
| [`cmd/`](cmd/) and [`internal/`](internal/) | Go CLI, Server and execution services |
| [`runtime/`](runtime/README.md) | Python Runtime Agent and toolsets |
| [`ui/`](ui/README.md) | React UI and Node static service |
| [`api/`](api/README.md) | Public OpenAPI, private schemas and shared fixtures |
| [`configs/`](configs/README.md) | Versioned Workflows, policies, instructions and Skills |
| [`deploy/`](deploy/) | Deployment examples |
| [`docs/`](docs/README.md) | Guides, specifications and research |
| [`tests/`](tests/) and [`testdata/`](testdata/) | Integration tests, evaluations and fixtures |
| [`tasks/`](tasks/BACKLOG.md) | Implementation status and verification evidence |
