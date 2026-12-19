# Deployment

[Documentation](README.md) · [Local walkthrough](guides/local-stack.md)

The baseline deployment is one host with PostgreSQL, one Contractor Server,
one or more Python Runtime Agents, and an optional Node UI. An external
OpenAI-compatible Gateway supplies the models. This guide covers the service
layout and installation sequence; the local walkthrough includes a first Run.
Only one Server may be active per database. A second process remains unready
until it acquires the Control Plane lease; the Kubernetes example uses a
`Recreate` update to avoid overlapping active pods.
The lease uses a dedicated PostgreSQL session, so connect directly to
PostgreSQL or through a session-pooling proxy, not transaction-mode pooling.
The active Server probes that session every second; a single probe may run up
to a ten-second tolerance window, so a brief client-to-database stall does not
stop the Server. Once a probe fails within that window, the Server closes both
listeners and stops the Scheduler. The window stays below the server-side
keepalive bound, so the Server stops before PostgreSQL releases the lock to a
standby. PostgreSQL applies the lease session's 30-second TCP user timeout only
on Linux; with PostgreSQL on another operating system, takeover after the
active Server's host vanishes can take minutes instead of about half a minute.
A standby that hits a transient acquisition stall reconnects and keeps
polling rather than exiting.

## Install the release

### Local Linux package

The [README command](../README.md#get-started) runs the latest GitHub Release's
installer. Use a regular account with a terminal, Bash, curl, tar, gzip,
sha256sum and flock on glibc Linux x86_64 (CI uses Ubuntu 24.04). Review
`install.sh` before running it if you prefer. It checks the archive against the
SHA-256 embedded at build time and refuses to replace an existing `./contractor`.
For a pinned or disconnected install, copy `install.sh` and
`contractor-linux-amd64.tgz` from the same release into an empty directory
and run `bash install.sh ./contractor-linux-amd64.tgz`.

The package contains the Go CLI and Server in `bin/contractor` and a
`bin/contractor-runtime` launcher with its private Python 3.13 environment,
the shipped configuration and PostgreSQL 17. The test data in `configs/e2e/`
and `configs/fixtures/` is available only in the source checkout.
The first launch initializes a private database using a Unix socket, applies
migrations and creates the local CA and certificates. Enter the admin password twice (at least 12 bytes).
The public API, control plane and Runtime use loopback ports 8080, 8443 and
9443. Keep `contractor/.local/` private. It holds the database, keys, password
hash and the CLI bearer token in `secrets/api-token`.

The stack runs in the foreground. Ctrl-C stops the services. Run
`./contractor/start.sh` to reuse this installation. Back up the stopped
installation before making changes. This installer handles fresh installs only.
Provision the [model gateway](#llm-gateway), optional workflow tools and UI
separately. See the [local guide](guides/local-stack.md) for credential settings.

### Service installation

Build the commands and install locked Runtime/UI dependencies using
[development setup](development.md#build-the-commands). The following commands
assume `contractor` is on `PATH`. On a service host, install the built binaries,
configuration tree, Runtime environment and UI build under paths owned by its
service account; use absolute executable paths in the service manager.

Server and ordinary Runtime target Linux and macOS. The deterministic CI stack
runs on Linux; a cross-compiled binary alone does not verify another host.
Podman execution requires a separately provisioned Linux host with local
rootless Podman and the cgroup capabilities in the [Podman guide](../deploy/podman/README.md).
The [Ansible role](../deploy/ansible/README.md) provisions such hosts with the
Runtime Agents and the prerequisites of the capabilities chosen for them.

## Services and network

| Service | Baseline address | Access |
| --- | --- | --- |
| Server public API | `127.0.0.1:8080` | HTTPS reverse proxy for browsers and CLI |
| Server private Control Plane | `https://127.0.0.1:8443` | Runtime Agents with deployment mTLS identities |
| Runtime control and A2A | `https://127.0.0.1:9443` | Server with its Control Plane mTLS identity |
| Node UI | `127.0.0.1:4173` | HTTPS reverse proxy serving static UI |
| PostgreSQL | Operator-provided DSN | Server only |
| LLM Gateway | Configured API base | Server Planners and Runtime Workers |

Use separate same-site HTTPS origins such as `https://ui.contractor.example`
and `https://api.contractor.example`. The browser calls the API directly;
configure its exact UI origin in Server's `browserOrigins`. Forward public API
HTTP and WebSocket traffic to Server. Node receives the public API origin and
no bearer token or model credentials. See [UI deployment](../deploy/ui/README.md).

For remote Runtime hosts, change private listen/advertised addresses and issue
certificates whose SANs match those hosts. Use a unique Runtime certificate,
listener port and work root for each process. Keep private mTLS listeners off
the public reverse-proxy routes. Each Runtime advertises its startup capacity
(`--allocation-slots`, 1–4, default 4). Different processes may have different
capacities; each slot is eligible only for the capabilities its Runtime advertises.

## Identity, configuration and storage

For the one-host layout, initialize deployment identities and the local login
from the repository/release root:

```shell
contractor pki init-ca
contractor pki issue-control-plane
contractor pki issue-runtime --name runtime-local
umask 077
mkdir -p .local/secrets
contractor server auth hash-password \
  --user-id=local-user --username=admin > .local/secrets/local-auth.yaml
```

The PKI files live under `.local/pki`; keep the CA private key and leaf keys
protected. Password hashing reads the password from the terminal and stores
only its hash. Perform this bootstrap once for a fresh installation.

The Control Plane and Runtime Agent leaf certificates are valid for 365 days,
but never past the deployment CA's own expiry: a leaf issued or renewed within
a year of the CA expiring is clamped to the CA's `NotAfter`. Both processes log
their leaf and the deployment CA expiry at startup and warn during the last
30 days of each. Because a leaf never outlives the CA, an approaching CA expiry
breaks every private mTLS link and cannot be fixed by leaf renewal alone; the
CA warning advises rotating the CA and reissuing leaves. Set the Server's
`--cert-expiry-warning-window` (or `CONTRACTOR_CERT_EXPIRY_WARNING_WINDOW`, for
example `720h`) and the Runtime's `--cert-expiry-warning-days` (or
`CONTRACTOR_CERT_EXPIRY_WARNING_DAYS`) to change that lead time. Before expiry, stop the affected processes, renew their leaves,
then restart them so their in-memory TLS contexts load the new certificates:

```shell
contractor pki renew-control-plane
contractor pki renew-runtime --name runtime-local
```

Renewal reuses each existing private key and preserves its DNS, IP and URI SANs.
The Runtime Agent therefore keeps the same principal and Operations-assigned
labels. The standalone `contractor-pki` tool offers `renew-control-plane` and
`renew-agent --name ...` for the same operation. Re-issuing with `--force`
generates a new key and changes the Runtime principal; use that only for an
intentional key rotation. The deployment CA has a separate ten-year validity
period and is not renewed by these leaf commands.

Create `.local/server.yaml` with non-secret process settings. Relative paths
are resolved from that file, so this example uses `../configs` for the catalog:

```yaml
apiVersion: contractor/v1alpha1
kind: ServerConfig
spec:
  listen: 127.0.0.1:8080
  privateListen: 127.0.0.1:8443
  privateUrl: https://127.0.0.1:8443
  operatorConfigRoot: ../configs
  managedConfigRoot: managed-configs
  localAuthFile: secrets/local-auth.yaml
  browserOrigins:
    - https://ui.contractor.example
  insecureLoopbackCookie: false
  trustedProxies:
    - 127.0.0.1
  caFile: pki/ca.crt
  certificateFile: pki/control-plane.crt
  privateKeyFile: pki/control-plane.key
  artifactBlobBackend: postgresql
```

Replace the example origin with the real proxy origin, and list the reverse
proxy's own source address in `trustedProxies` so failed logins are throttled
per browser client from `X-Forwarded-For` rather than per proxy; leave the list
empty when clients connect to Server directly. The
[local configuration](../configs/server.local.yaml) shows additional timeout
and diagnostics settings, with an explicitly insecure loopback browser mode.
Process settings follow `defaults < YAML < environment < flags` and require a
restart. [Timeout configuration](operations/timeout-configuration.md) owns the
settings table and independent deadline rules.

| Data | Persistence requirement |
| --- | --- |
| Execution, artifact metadata and PostgreSQL-backed payloads | Back up PostgreSQL |
| Filesystem-backed payloads | Back up the separate blob root along with its PostgreSQL metadata |
| Operator and managed configurations | Retain both roots; production managed storage must support hard links and durable publication |
| Login, PKI and encrypted-credential master key | Retain owner-only files; the master key is needed to decrypt stored credentials |
| Runtime workspaces | Disposable allocation data; cleanup must finish before reusing a slot |

Server creates the managed root and its kind subtrees at startup. If one is
later removed or unmounted, publications fail and the current configuration
stays in effect until the subtree is restored.

The [no-PVC Kubernetes example](operations/artifact-blob-storage.md#deployment-without-pvc)
is a disposable exception: its `/managed` memory volume loses every
API-published configuration version on pod replacement. Use only baked-in
operator configurations there. Do not bind credentials, admin keys or
RuntimeConfigs to a Gateway published in that ephemeral root.

The default payload policy is `auto`: a configured writable file root stores
new payloads above the inclusive inline threshold; smaller payloads and writes
without available filesystem storage use PostgreSQL. Existing blobs retain
their own backend. Configure `artifactBlobPath` and `artifactBlobInlineMaxBytes`
in ServerConfig, or force a new-write backend explicitly. S3 is not implemented. Storage, backup implications and
offline cleanup are described in [artifact blob storage](operations/artifact-blob-storage.md).
Each Artifact binding keeps at most 2,000 revisions and 1 GiB of history by
default; `artifactHistoryMaxRevisions` and `artifactHistoryMaxBytes` raise or
lower that limit ([retained history](operations/artifact-blob-storage.md#retained-history)).

The Gateway endpoint and model aliases belong to immutable documents under
`configs/llm-gateways` and `configs/model-policies`. The shipped catalog uses
`local-litellm@1` and the digest-qualified model routes compiled from `deploy/models/`; verify that both Server
and Runtime hosts can reach the selected Gateway. Tokens remain outside YAML.
For the shipped development credential selectors, set the bootstrap token
variables described in [the local walkthrough](guides/local-stack.md).
Their exact Gateway selector defaults to `local-litellm@1`. Override it with
ServerConfig `spec.developmentLlmGateway`, `CONTRACTOR_DEVELOPMENT_LLM_GATEWAY`
or `--development-llm-gateway`, using the same file/environment/flag precedence.
This binds only the development bootstrap tokens; ordinary managed credentials
keep their own pinned Gateway identity. Registry heartbeat and confirmed-lease
defaults remain 10 and 60 seconds and are not new ServerConfig settings.
For managed LiteLLM keys, configure the persistent encryption key and exact
admin binding in [Gateway credentials](operations/gateway-credentials.md), then
select the issued credential in the Workflow or Run execution configuration.

## LLM Gateway

The local model source is `deploy/models/`: model capabilities and upstream
routes are in `catalog/*.yaml`, initial role selection in `selection.yaml`, and
portable role budgets in `roles.yaml`. All four roles initially select
OpenRouter `z-ai/glm-5.3-flash`, with a 1,000,000-token operating window and a
128,000-token output capability ceiling. These conservative values fit the
[OpenRouter endpoint capacities](https://openrouter.ai/api/v1/models/z-ai/glm-5.3-flash/endpoints)
checked on 2026-10-21; they are operator metadata, not live discovery.

To switch the bootstrap model, add a profile and change `defaultModel`, or
set a role override, for example:

```yaml
defaultModel: glm-5.3-flash
roles:
  summarizer: another-deployed-model
```

Run `make model-config` and `make model-config-check`. The compiler validates
the five immutable standard policy versions and budgets against `roles.yaml`.
It emits up to five compatible model-specific ModelPolicies per profile,
`configs/model-selection.json` and
[`deploy/litellm/litellm_config.yaml`](../deploy/litellm/litellm_config.yaml).
The Server/Runtime continue to consume ordinary resolved ModelPolicies;
Workflow and AgentTemplate references need no mass rewrite. The generated
model-choice catalog makes model-specific policies available for Run/Eval
selection. `selection.yaml` supplies the initial deployment choice; a Run pins
its resolved selection and never reads this file during execution.

Each Gateway alias includes the upstream model identifier, profile digest and
role. All deployed profiles have separate routes: switching selection does not
rewrite a route used by another Run. Keep profiles needed by active Runs.
Changing profile content creates new aliases, and removing a profile removes
its generated model-specific policies and routes. History records the requested
route and configuration digest; only provider evidence can establish a weights
revision. The generator never contacts a provider, reads credentials or applies
changes to running services. It prevalidates all inputs/targets and replaces
individual files atomically. An interrupted multi-file write fails check mode;
rerun generation before applying. Unknown fields, duplicate keys, YAML aliases,
symlinks, literal key fields and unsafe endpoints are rejected.

Context capacity, per-response output and cumulative spend are independent.
Generation rejects a role output budget above the model's declared output
capacity; it never silently raises or shrinks the role budget. Terminal-summary
triggers remain in AgentTemplates. Byte limits (including the 512 KiB summary
projection and 4 MiB Planner request/response bounds), tool read sizes and
request timeouts do not scale with context. Choosing a smaller summarizer still
requires validating that the actual projection fits its token window.

The bundled `run.sh` loads the OpenRouter inference key. A profile using another
provider's environment name also needs that variable passed by its deployment
launcher; selecting a profile does not provision provider credentials.

The `qwen4-orcarouter` profile targets LM Studio through the deployment's
`host.containers.internal:1236` forward and pins a 262,144-token loaded window.
Provision that forward and `LM_STUDIO_API_KEY` before deploying its routes.
An unauthenticated LM Studio server can use a non-secret placeholder key.
For `lm_studio/` profiles, HTTP is allowed on loopback/private IP literals,
`localhost` and `host.containers.internal`; other endpoints require HTTPS.
Use Operations to select the deployed profile on an existing stand. Changing
the bootstrap selection changes only `initialSelection` for a new installation.
The internal `inferenceRoutes` index includes exact aliases for all compatible
roles including compactor. A custom policy must use a deployed alias.

The run script uses digest-pinned LiteLLM
and PostgreSQL images, retains LiteLLM's virtual-key database in a named Podman
volume, and keeps the proxy itself in the foreground. Create owner-only
local bootstrap keys and a database password before the first start, and save a
dedicated OpenRouter inference key in `.local/secrets/openrouter-api-key` with mode `0600`. An
OpenRouter management key provisions inference keys; keep it separate from
LiteLLM and never use it as the upstream inference key:

```shell
umask 077
mkdir -p .local/secrets
printf 'sk-%s\n' "$(openssl rand -hex 32)" > .local/secrets/litellm-master-key
printf 'sk-%s\n' "$(openssl rand -hex 32)" > .local/secrets/litellm-salt-key
openssl rand -hex 32 > .local/secrets/litellm-postgres-password
CONTRACTOR_LITELLM_MASTER_KEY_FILE="$(pwd)/.local/secrets/litellm-master-key" \
CONTRACTOR_LITELLM_SALT_KEY_FILE="$(pwd)/.local/secrets/litellm-salt-key" \
CONTRACTOR_LITELLM_POSTGRES_PASSWORD_FILE="$(pwd)/.local/secrets/litellm-postgres-password" \
CONTRACTOR_OPENROUTER_API_KEY_FILE="$(pwd)/.local/secrets/openrouter-api-key" \
  deploy/litellm/run.sh
```

`Ctrl-C` removes the proxy container but deliberately leaves
`contractor-litellm-postgres` and its named volume intact. The master key file
is also the `adminKeyFile` used by Contractor's exact Gateway binding; the salt
key remains LiteLLM-only. The upstream inference key is read from its file and
passed to Podman by environment name. The database password and derived DSN
also travel by environment name, keeping all credential values out of process
arguments. All credential files must be regular, owner-only files with one
nonempty value. Use a URL-safe password (letters, digits, `_` and `-`), as
generated above. The launcher needs Python 3 for portable file validation.
None of these files belongs in repository YAML. Retain the original password
for an existing PostgreSQL volume: editing its file does not rotate the stored
password. Only generate these files once, before initial installation.

Restart the proxy to load new model routes and restart the Server to load
newly generated catalog content. Existing Run snapshots retain their selection. Existing named PostgreSQL
containers and volumes must be retained so managed Gateway credentials survive.

## Local trace viewer

For local OTLP trace inspection, use the single-container
[Phoenix profile](../deploy/phoenix/README.md):

```shell
deploy/phoenix/run.sh up
```

Its UI is at `http://127.0.0.1:6006`, and its SQLite data is bind-mounted in
`.local/phoenix`. No additional PostgreSQL, ClickHouse, Redis or S3 service is
required. The profile includes a RuntimeConfig example for the existing
`otlp-http@1` exporters; enabling it for a Run remains an explicit choice.

## PostgreSQL baseline change

For a fresh database follow [Start and verify](#start-and-verify). The
2026-12-17 pre-production baseline installs version 1. **Stop if the
database has the previous ledger**, including version 1 with a different
checksum. The new Server and migrator reject it as drift
([PER-R30](spec/platform/persistence.md)). Never delete, edit or reseed
ledger rows on an existing installation.

### Offline transfer for the retired chain

The sequence below assumes a dedicated Contractor database in the public
schema, the same PostgreSQL major version and compatible roles, extensions
and locale. Rehearse on private copies. If any assumption or check fails,
keep the original database and binaries together and stop the transfer.

Retain a verified copy of the pre-fold migrator and its source revision
with the private recovery materials before retiring the old Git history.
The binary from release/v.2.3 alone cannot reach version 17.

1. Pause admission, drain allocations and stop all writers. Take and verify
   a recoverable backup, including [external blobs](operations/artifact-blob-storage.md),
   managed configuration and installation keys. Keep the original unchanged.
2. On an isolated restore of the source, run the pre-fold migrator from
   `412a1b2cbbac2348394910fa690a49e27788d40c` to version 17. A release/v.2.3
   database starts at version 1. Use that revision’s deployment instructions.
   For pending conversions supply the restored filesystem root to the old
   migrator with `--artifact-blob-path` and the complete reviewed allocation
   for the target model inventory with `--model-allocation` and matching
   configuration roots. Stop on drift, missing blobs, unresolved holds or
   failed preflight. Confirm all 17 checksums and a zero-application replay.
   The new migrator cannot perform those conversions.
3. On a separate empty reference database run the new migrator. Before
   comparing schemas, verify the restored version 17 schema against a clean
   installation of that revision. Stop on any drift. On the **isolated
   restore only**, replace the definitions of
   `contractor_eval_series_id(text,text,text,integer,bytea)` and
   `contractor_valid_model_limits(jsonb)` using the complete definitions from
   `000001_baseline.sql` with `CREATE OR REPLACE FUNCTION`, in one transaction
   under the schema owner. Both expressions are unchanged. Their SQL-standard
   bodies bind names before restore (PER-R46). Do not alter the source
   installation or either migration ledger. Compare
   `pg_dump -Ox --schema-only --exclude-table=public.contractor_schema_migrations`
   from both databases with the same client, ignoring only the random
   psql restrict tokens. Require equality. Preserve ownership and grants
   separately if using the owner/ACL exclusions shown here.
4. Assemble a **third, empty target** from the following four dump files
   in order. With the destination selected, load all four using
   `psql -X -v ON_ERROR_STOP=1 -1 -f pre.sql -f rows.sql -f ledger.sql -f post.sql`.
   Use private storage for the dumps and the intended object owner for restore.

   | File | Source | pg_dump options |
   | --- | --- | --- |
   | `pre.sql` | Fresh reference | `-Ox --section=pre-data` |
   | `rows.sql` | Restored version 17 | `-Ox --data-only --exclude-table=public.contractor_schema_migrations` |
   | `ledger.sql` | Fresh reference | `-Ox --data-only --table=public.contractor_schema_migrations` |
   | `post.sql` | Fresh reference | `-Ox --section=post-data` |

   The source supplies all business rows, bootstrap settings and sequence
   positions exactly once. Installing foreign keys and triggers last permits
   cyclic references and avoids replaying effects such as hold accounting.
5. Check schema, table counts, row contents, sequence positions, generated
   values, external payloads and grants against the restored source. Check
   the target ledger against the fresh reference. Require a zero-application
   replay with the new migrator, record the old and new versions and backup
   verification in the deployment manifest, then verify readiness with
   admission paused. Resume only after verification. Before new writes,
   roll back by selecting the retained original installation as a unit.
   After new writes, reconcile them before any rollback.

## Transfer model capacity offline

On a new installation run ordinary migrations. The first Server start binds
one place per deployed profile and two tool lanes. A deployment without a
model catalog uses the single shared key `*`. A change to the bootstrap
selection alone preserves the catalog digest and existing choices.

Before migrating an initialized database from a shared limit or changing
profile IDs, identities or routes, stop all writers and keep the original
roots, binaries and a verified recoverable backup together. Restore into an
isolated database first and include any external blobs in the rehearsal.
Use the target binary and the exact roots intended for startup.

1. Run `contractor server config validate --root ./configs --managed-root ./managed-configs`.
   Record `catalog_digest` and `profile_ids`. Read the source row with
   `SELECT revision, max_concurrent_tool_runs FROM scheduler_settings WHERE singleton`.
   Review the source model allocation separately. Never distribute an old
   total automatically. Keep local Qwen at one on the home GPU.
2. Write an allocation file containing exactly the target IDs. Replace the
   example digest and revision with the verified values. Four places on the
   other route are illustrative and require an operator capacity decision.

   ```json
   {
     "expectedRevision": "3",
     "catalogDigest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
     "modelLimits": {"qwen4-orcarouter": 1, "glm-5.3-flash": 4}
   }
   ```

3. Run `contractor server migrate --operator-config-root ./configs --managed-config-root ./managed-configs --model-allocation ./allocation.json`.
   The migrator excludes the active Server, checks the ledger and validates
   saved server choices and executable Runs, checks and prepared bindings
   in the migration transaction. Pages cover up to four Run snapshots, one
   Audit snapshot or sixteen prepared bindings, at most 16 MiB per page.
   A missing required route blocks activation. Restore it in the target or
   finish dependent work on the source first. A removed Project preference
   stays recorded as unavailable and its owner can return to inheritance.
   Review the reported count. The tool limit stays unchanged.
4. Record the applied schema version, catalog digest and settings revision.
   Verify the result before startup, including after any timeout or lost
   reply. Read `SELECT max(version) FROM contractor_schema_migrations` and
   on the target schema read `SELECT revision, catalog_digest, model_limits, max_concurrent_tool_runs FROM scheduler_settings WHERE singleton`.
   An applied semantic replacement advances the revision once. An exact
   retry at that result makes no change. On drift or an uncertain outcome
   keep the target stopped, compare the ledger and settings to the backup,
   and validate a new plan against the actual source before proceeding.
   Restore the matched backup and roots into an isolated recovery target if
   necessary. Never edit migration rows or retained snapshots.

## Start and verify

Supply the database DSN and, for CLI access, a bearer token through the service
environment. These example values must be replaced:

```shell
export CONTRACTOR_DATABASE_URL='postgres://contractor:password@127.0.0.1:5432/contractor?sslmode=disable'
export CONTRACTOR_PUBLIC_BEARER_TOKEN='replace-with-an-api-token'
contractor server config validate --root ./configs
contractor server migrate
contractor server run --config .local/server.yaml
```

`config validate` checks the operator root and its sibling `managed-configs/`
without creating directories. It and `server run` derive that sibling from the
cleaned operator root, so `configs/` and `configs` are equivalent, and Server
rejects overlapping roots before it creates a missing managed root. If Server
uses a different managed root, pass the same path with `--managed-root`.
Offline validation requires every AuditProfile standard to be bundled under
the operator root; it reports an error for a database-only standard that it
cannot verify.

The DSN above assumes a local database; configure PostgreSQL TLS for a remote
database. Migrations are forward-only and run in one transaction. A concurrent
migrator of the same schema (the first existing schema in `search_path`) polls
for that schema's migration leader's advisory lock until it is released, the
caller cancels, or the whole migrator deadline expires; other schemas in the
same database migrate independently. Once it holds the
lock, each statement is limited to 120 seconds and each lock wait, on a
relation or a row, to 10 seconds by default; for a large upgrade raise them with
`--statement-timeout` and `--lock-timeout` (or
`CONTRACTOR_MIGRATE_STATEMENT_TIMEOUT` and
`CONTRACTOR_MIGRATE_LOCK_TIMEOUT`, which the flags override). The lock timeout
must be shorter than the statement timeout, and the whole run, every pending
migration file together, is allowed at least 15 minutes or the statement
timeout plus about 5 minutes. A run whose connection is lost while it applies
a file fails only at that run deadline. These settings
apply only to `migrate`, not to ServerConfig database budgets. A failed or
timed-out run applies nothing, so it can simply be run again; the
[migration rules](spec/platform/persistence.md#schema-migrations) and their
limits (LIM-PER-9 to LIM-PER-13) are specified with persistence. Keep Server
running while starting a Runtime in another terminal:

```shell
runtime/.venv/bin/contractor-runtime \
  --control-plane-url https://127.0.0.1:8443 \
  --advertised-control-url https://127.0.0.1:9443 \
  --advertised-a2a-url https://127.0.0.1:9443 \
  --listen 127.0.0.1:9443 \
  --ca-file .local/pki/ca.crt \
  --certificate-file .local/pki/agents/runtime-local.crt \
  --private-key-file .local/pki/agents/runtime-local.key \
  --work-root .local/runtime/runtime-local
```

For document-generation Workflows add the required
[local workspace and validator capabilities](guides/project-workflows.md#runtime-workspace-requirements)
before startup. Capabilities are probed once; restart the process after changing
its tool environment. [Runtime configuration](operations/runtime-configuration.md)
covers labels and adapter placement.

HTTP and scanner tools reach public and private-network targets, but refuse
loopback and link-local targets unless a Project HTTP target points there. When
application targets live on the Runtime host, allow those networks explicitly
with a repeatable `--allowed-target-network CIDR` (or
`CONTRACTOR_ALLOWED_TARGET_NETWORKS`), for example `127.0.0.0/8`. Server,
Runtime and other infrastructure endpoints and cloud metadata addresses remain
refused even inside an allowed network; see the
[target policy](spec/platform/security.md).

Start the built UI behind its HTTPS proxy:

```shell
make ui-build
CONTRACTOR_UI_API_BASE_URL=https://api.contractor.example \
  node ui/server/index.mjs
```

Verify Server `/readyz`, UI `/healthz`, browser login and the Runtime's confirmed
idle slot in Operations. Follow the [CLI guide](guides/cli.md) to configure a
context, then inspect `contractor check` and `contractor ops agents`. Execute
the artifact-copy example in the local walkthrough to check the full boundary.

## Upgrades and operational references

### MCP Gateway connections

Register upstream MCP services and their secrets in LiteLLM. One Contractor
Run pins one Gateway connection; that Gateway may expose several services.
Each ordinary ADK AgentTemplate selects its exact function names, for example
`docs-lookup` and `support-explain`. The selections remain separate even when
the restricted Gateway key grants both functions. Each consuming allocation
owns its own MCP client. Native-only allocations receive no MCP settings or key.

Use the exact Streamable HTTP URL: a service route such as
`https://gateway.example/docs/mcp`, or the unified
`https://gateway.example/mcp/`. The final slash is significant: `/mcp` can
redirect and Contractor rejects redirects. HTTPS is required outside isolated
loopback fixtures. Configure the approved CA and the existing `tool-http`
proxy route where required; this route is independent of model inference.

In LiteLLM, provision a dedicated restricted virtual key with effective
`mcp_servers` and `mcp_tool_permissions` grants, including any inherited team
permissions. Check both list and call denials for excluded tools and services.
An ordinary model key must have no MCP grant. Import the restricted key in
**Operations → Configuration → Set up MCP connection**, publish `worker.mcp`
with that exact endpoint and credential reference, then explicitly bind a
Runtime label. Select the connection when configuring the Run. Never import
the LiteLLM master key. `key_type: llm_api` alone does not establish isolation.
The operator owns upstream policy; a published connection is not a successful
remote availability check. Runtime verifies discovery before starting a Worker.

Rotate by importing a new credential identity and publishing a new immutable
RuntimeConfig version, then explicitly rebind for future Runs. Existing Runs
keep their pinned refs. Repeat displays changed bindings for review. Credential
deletion obeys binding, Run and unreleased allocation holds; deleting a local
reference does not revoke the upstream key. Grant or upstream changes can
invalidate a previously published connection at its next allocation.

Observe safe preparation categories and ordinary tool/Worker metrics. Keep
tokens, cookies, session IDs and request headers out of logs and tracing. A
business `isError` differs from a transport failure. A lost dispatched reply is
an unknown outcome and must not be automatically replayed. The pinned Gateway
can create a new upstream session for separate operations; no upstream session
affinity is promised. Discovery is not a model call; normal mixed turns retain
the ordinary Worker budgets and cumulative provider token accounting.

Upgrade Server, Runtime and the strict UI contract together. Pause admission,
drain or cancel allocations and confirm releases before rollback. A failed
release keeps its slot fenced. Draining alone does not make an older binary
able to decode retained MCP documents or snapshots. Use a compatible revision
or an explicitly planned recoverable backup restoration; there are no legacy
readers. The focused offline qualification is
`make test-toolset-runtime-configuration-release`; it does not deploy services
or qualify arbitrary MCP services. Generic MCP remains excluded from Audits,
model-free Workers, Planners and auxiliary model calls.

For a Server/private-contract change, pause new work, drain or cancel active
allocations and confirm release before replacing Server and Runtime together.
Check the [baseline change](#postgresql-baseline-change) before applying
migrations. Back up durable state, restart and verify before resuming
admission. Follow [Runtime upgrade rules](operations/runtime-configuration.md#worker-session-mode-upgrade)
for immutable snapshots and rollback constraints. A compatible UI can be
rebuilt and restarted independently.

For running services, use the [operations index](operations/README.md) for
timeouts, credentials, metrics, profiling and cleanup. Use [testing](testing/README.md)
to choose release checks. [Deployment tooling](../deploy/README.md) separates
reusable operations from concrete installation inputs in ignored `.local/` state.
Deployment examples under `deploy/` cover the
[independent UI](../deploy/ui/README.md), [Server blob storage without PVC](operations/artifact-blob-storage.md#deployment-without-pvc)
(PostgreSQL by default, with an opt-in filesystem overlay),
[Runtime labels](../deploy/runtime-labels/README.md), [Podman](../deploy/podman/README.md)
and [Runtime Agent hosts with Ansible](../deploy/ansible/README.md);
they are component examples and require the remaining services above.

### Changing the active model selection

After deploying profiles and their Gateway routes, use **Operations → Settings →
Models** to change the default or a role override for new executions. PostgreSQL
stores this selection with a revision; `selection.yaml` initializes it only on
the first startup. Restarting or regenerating files does not reset a saved
selection. Removing a selected model makes startup fail until a valid deployment
and saved selection agree. The UI does not install provider credentials or
provision remote routes.

An owner with Operations access can set one default in **Project → Settings**
or restore inheritance. An explicit Project choice replaces the server role
defaults for new Runs and check drafts. Authored Workflow policies, including
an explicit summary or compaction source, still apply. Review the projected
routes and possible continuations before creating work. A check retains
its choices at draft creation. A prepared Eval retains its binding through
submission. Run history shows requested aliases and exact policy digests per
consumer. Provider weight revisions remain unknown unless observed. Context
capacity comes from the profile, role spending/output budgets from `roles.yaml`,
and the terminal-summary trigger and instructions from the AgentTemplate.
