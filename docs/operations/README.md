# Operations

[Documentation index](../README.md)

Start with [deployment](../deployment.md) for installation, topology and startup.
The references below cover ongoing operation and component-specific settings.

| Task | Guide |
| --- | --- |
| Configure process settings and independent deadlines | [Timeout configuration](timeout-configuration.md), [local ServerConfig](../../configs/server.local.yaml) |
| Inspect Runtime capabilities, bind labels and plan upgrades | [Runtime configuration](runtime-configuration.md), [deployment examples](../../deploy/runtime-labels/README.md) |
| Manage encrypted LiteLLM virtual keys | [Gateway credentials](gateway-credentials.md) |
| Choose PostgreSQL or filesystem payload storage and clean orphan blobs | [Artifact blob storage](artifact-blob-storage.md) |
| Configure Git SSH keys, import and retention | [Git artifacts](../guides/git-artifacts.md) |
| Deploy the independent Node UI | [UI deployment](../../deploy/ui/README.md) |
| Provision allocation-scoped Podman execution | [Podman deployment](../../deploy/podman/README.md), [Runtime policy](../../runtime/PODMAN.md) |
| Inspect metrics, retention and missing data | [Operations performance](performance.md) |
| Understand Runtime memory costs and workspace digest optimization | [Runtime memory investigation](runtime-memory-2026-09-19.md) |
| Understand Server RSS and allocation-heavy read paths | [Server memory investigation](server-memory-2026-09-19.md) |
| Enable and use loopback Go profiling | [Go profiling](go-profiling.md) |
| Verify a deployment change | [Testing](../testing/README.md) |

Server, Runtime and UI settings have separate owners. Workflow execution
policies live in the [configuration catalog](../../configs/README.md);
Runtime labels select infrastructure; Run metadata labels group Runs.
See the [specification index](../spec/README.md) for those contracts.

## Adjust model capacity

Open **Operations → Settings** to edit the server-wide limits. Each active Run
step takes one place per distinct model profile, even if several roles use the
same profile. A step that needs two profiles waits until both are available.
Steps without a model use the separate tool limit. Runtime slots can still
constrain either kind of work.

1. Check **Occupied places** and its observation time. A waiting Run is one
   observed example. Missing or mismatched observations mean usage is unknown.
2. Save the limits together. If another operator changed the settings, reload
   the saved values and review the change again. A lower limit leaves active
   steps running. **Draining** indicates that current usage exceeds the new
   limit. New steps can enter once usage falls below the limit.
3. Set the server default separately. **Project → Settings** lets a project
   inherit it or choose a model for new Runs and Audit drafts. Check the
   preview for Workflow overrides. Existing Runs and prepared Eval members
   retain their pinned choices. Each new step uses the current limits.

Use the [offline transfer procedure](../deployment.md#transfer-model-capacity-offline)
for an existing installation moving to per-profile limits or changing its
route inventory. Keep local Qwen (`qwen4-orcarouter`) at one place on the
home GPU. The [two-project process test](../../tests/e2e/model_capacity_test.go)
verified independent progress and shared occupancy with a scripted Gateway.
It did not measure GPU throughput.
