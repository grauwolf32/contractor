package archtest

// This file is the Server's layer table: the single place that says which
// way Go dependencies may point. TestLayerDependencies (check_test.go) reads
// the imports of every non-test package under api/, cmd/, internal/ and
// tools/ and enforces it:
//
//   - every package belongs to exactly one layer;
//   - a package imports only packages of its own layer or a lower one;
//   - an upward import fails unless knownViolations lists it with a reason
//     and the intended fix;
//   - a knownViolations entry that no longer matches an upward import fails,
//     so fixed violations leave the list.
//
// Go itself rejects import cycles, so imports within one layer are allowed.
//
// SQL needs no import, so TestUpwardReadsNameTheirAcceptance in
// internal/persistence reads layers as data to hold table reads to the same
// stack (PER-R23): keep it a literal with a string name and string package
// entries per layer.

// layers lists the layers from the bottom up. An entry is a package path
// relative to the module root; "dir/..." covers dir and every package below
// it, and an exact entry wins over a pattern.
var layers = []layerSpec{
	{
		name: "foundation",
		role: "dependency-free helpers, embedded API schemas and test support",
		packages: []string{
			"api/...",
			// The public error code registry that domain errors report.
			"internal/apierror",
			"internal/artifacts/policy",
			"internal/helpers/cabundle",
			// The claim lifecycle of one controller pass that the Audit
			// controller and the Eval coordinator share (PER-R26).
			"internal/claimpass",
			"internal/helpers/clone",
			"internal/helpers/contentdigest",
			// Wire fixture helpers for contract tests; standard library only.
			"internal/contracts/contractstest",
			"internal/credentialerrors",
			"internal/helpers/documentnumber",
			"internal/helpers/disktest",
			"internal/helpers/exactinteger",
			// The YAML scalar and member-name rule of JSON-compatible source
			// documents (SCN-R124) that scan preparation and the Audit
			// inventories share.
			"internal/helpers/documentyaml",
			"internal/httpapi/httpx",
			"internal/mtlstest",
			// The public list page bound shared by handlers, stores and the CLI.
			"internal/helpers/pagelimit",
			// Schema-isolated test pools; pgx and standard library only.
			"internal/persistence/postgrestest",
			"internal/profiling",
			"internal/publicclient/generated",
			"internal/helpers/randomid",
			"internal/helpers/requestid",
			// The one secret-matching rule (OBS-R31, LIM-OBS-3) that telemetry,
			// the Planner span filters and the Agent Card scan share.
			"internal/helpers/secretmatch",
			"internal/helpers/securefile",
			"internal/helpers/sourcezip",
			"internal/helpers/strictjson",
			"internal/helpers/zipdirectory",
		},
	},
	{
		name: "kernel",
		role: "wire contracts, persistence, authentication and transport security",
		packages: []string{
			"internal/auth",
			"internal/contracts",
			// Catalog test receipts enforce the shared key and digest contracts.
			"internal/configtest",
			"internal/runtimewire",
			"internal/contracts/auditcontract",
			"internal/contracts/memorycontract",
			"internal/contracts/control",
			"internal/contracts/engagementcontract",
			"internal/contracts/llmgateway",
			"internal/contracts/reporting",
			"internal/contracts/runlabels",
			"internal/contracts/runtimesettings",
			"internal/contracts/scan",
			"internal/stageresult",
			"internal/localpki",
			"internal/mtls",
			"internal/persistence",
			"internal/persistence/migrations",
			"internal/persistence/postgres",
			// Test support: the plans, rows read and trigger calls of statements,
			// and the statements of SQL text.
			"internal/persistence/explaintest",
			// Test support: the advisory lease that lease-fenced writes prove.
			"internal/persistence/leasetest",
			// Test support: holds the migrated schema's state sets to Go.
			"internal/persistence/statesettest",
		},
	},
	{
		name: "platform",
		role: "infrastructure services: artifacts, telemetry, settings, previews",
		packages: []string{
			"internal/artifacts/preview",
			"internal/artifacts",
			"internal/artifacts/postgres",
			"internal/artifacts/postgres/artifactpgtest",
			"internal/artifacts/blob",
			"internal/artifacts/blob/backends",
			"internal/artifacts/blob/backends/filesystem",
			"internal/artifacts/blob/backends/postgres",
			// Test setup of the Artifact state other packages' flows create.
			"internal/artifacts/artifactstest",
			"internal/gatewayrecovery",
			"internal/httpapi/artifacttransfer",
			"internal/performance",
			"internal/settingsstore",
			"internal/sourcebundle",
			"internal/telemetry",
		},
	},
	{
		name: "catalog",
		role: "static catalogs and executable configuration",
		packages: []string{
			"internal/agentskills",
			"internal/auditstandards",
			// The catalog loader; only the packages that load or publish the
			// catalog import it.
			"internal/config",
			// The AuditProfile model and its rules, read back from Audit snapshots.
			"internal/config/auditprofile",
			// The resolved Workflow model (the Run and Stage snapshot format), its
			// rules and the one code descriptor registry.
			"internal/config/resolved",
			// Loads catalogs together with the bundled skill and Audit standard checks.
			"internal/configload",
			// Test readers of resolved templates through production Workflow bindings.
			"internal/configload/configloadtest",
		},
	},
	{
		name: "domain",
		role: "pure domain cores without database access",
		packages: []string{
			"internal/auditdomain",
			"internal/auditstrategy",
			"internal/artifactops",
			"internal/findinganalysis",
			"internal/findingexport/...",
			"internal/auditpriority",
			"internal/evaldomain",
			"internal/scanplan",
		},
	},
	{
		name: "execution",
		role: "run execution: run store, runtime configuration, credentials, memory, planner, scheduler, control plane",
		packages: []string{
			// The Runtime Agent principal registry; a client of runtimeconfig labels.
			"internal/agentprincipal",
			"internal/engagement",
			"internal/controlplane",
			// Committed Registry reservations for other packages' tests.
			"internal/controlplane/controlplanetest",
			"internal/credentials",
			"internal/credentials/litellm",
			"internal/memory",
			"internal/planner",
			"internal/operations",
			"internal/planner/a2a",
			"internal/planner/router",
			"internal/planner/session",
			"internal/planner/stateview",
			"internal/planner/streamline",
			"internal/runstore",
			// Test setup of the Runs other packages' tests store.
			"internal/runstore/runstoretest",
			"internal/runtimeconfig",
			// RuntimeConfig fixtures of other packages' tests.
			"internal/runtimeconfig/runtimeconfigtest",
			"internal/scheduler",
		},
	},
	{
		name: "product",
		role: "product contexts and application services: audits, evals, projects, runs",
		packages: []string{
			"internal/auditbaseline",
			"internal/auditcontroller",
			"internal/auditimport",
			"internal/auditscan",
			"internal/auditservice",
			// Encrypted credential fixtures use actual Project and Audit reference readers.
			"internal/credentials/credentialstest",
			// Audit preparation implements a Control Plane port at the product layer.
			"internal/controlplane/engagementadapter",
			// The Audit store vocabulary, its PostgreSQL implementation and
			// the seam packages that export it.
			"internal/auditstore/...",
			"internal/evalcoordinator",
			"internal/evalservice",
			"internal/evalstore",
			"internal/findinghistory",
			"internal/findingintake",
			"internal/observations",
			"internal/gitimport",
			// The planner adapter that runs audit scans.
			"internal/planner/scan",
			"internal/projectlifecycle",
			"internal/projectstore",
			"internal/projectsitemap",
			"internal/operations/sitemapjoin",
			"internal/operations/openapiwork",
			"internal/operations/artifactcopy",
			"internal/operations/humaninput",
			"internal/operations/transform",
			"internal/operations/memorysnapshot",
			"internal/operations/publishfindings",
			"internal/rundeletion",
			"internal/runservice",
			"internal/runcost",
		},
	},
	{
		name: "edge",
		role: "HTTP adapters and the public API client",
		packages: []string{
			"internal/httpapi",
			"internal/httpapi/privateartifacts",
			"internal/httpapi/public",
			"internal/httpapi/public/events",
			"internal/publicclient",
		},
	},
	{
		name: "composition",
		role: "process wiring and commands",
		packages: []string{
			"cmd/...",
			"internal/app",
			"internal/cli",
			"tools/...",
		},
	},
}

// knownViolations are the upward imports that exist today. Each entry names
// why the import exists and how it should be removed. Do not add an entry to
// silence a new violation without both.
var knownViolations = []knownViolation{}

// forbiddenImports are imports the layers allow but a boundary inside a layer
// does not. TestForbiddenImports (check_test.go) fails when a package that
// from matches imports to. from is a package path, a "dir/..." pattern, or
// "..." for every package; each rule says why.
var forbiddenImports = []forbiddenImport{
	{
		from: "internal/auditservice/...", to: "internal/auditstore/claimstore",
		reason: "the owner-facing Audit service must not hold the commands the Audit controller " +
			"runs under its claim; it reaches Audits through the owner and query seams",
	},
	{
		from: "...", to: "internal/auditstore/auditstoretest",
		reason: "test support joins every Audit store seam, so production code would hold " +
			"the seams it must not, such as the claim-bound commands",
	},
}
