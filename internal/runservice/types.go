// Package runservice owns WorkflowRun creation orchestration shared by the
// public API and the trusted Audit Controller, and the public Run detail read
// from one database snapshot, plus exact Run repeat projections. It is the
// only layer that may request an Audit-managed publication mode.
package runservice

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/agentskills"
	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

var (
	ErrInvalid       = apierror.New(apierror.InvalidRequest, "Run creation request is invalid")
	ErrNotConfigured = errors.New("Run creation capability is not configured")
)

type RunReader interface {
	LookupRunIdempotency(context.Context, string, string, string) (runstore.WorkflowRun, bool, error)
	GetRun(context.Context, string) (runstore.WorkflowRun, error)
}

type PublicRunWriter interface {
	CheckModelSelection(context.Context, string, *string, settingsstore.ModelSelectionPin) error
	PinRuntimeLabels(context.Context, []string, resolved.RuntimeRequirements) (runtimeconfig.RunSnapshot, error)
	CreateRunIdempotent(context.Context, runstore.CreateRunIdempotentParams) (runstore.WorkflowRun, bool, error)
	SetRunSkillSelections(context.Context, string, []agentskills.RunSkillSnapshot) error
	TransitionRun(context.Context, string, runstore.WorkflowRunState, runstore.WorkflowRunState, runstore.Reason) (runstore.WorkflowRun, error)
}

// FindingCheckWriter supplies the Finding owner's transaction-bound selection.
// Ordinary Run callers need no Finding dependency until they select this mode.
type FindingCheckWriter interface {
	PrepareFindingCheck(context.Context, string, contracts.FindingCheck) (map[string]contracts.ExactArtifact, error)
	SetAuditCompletion(context.Context, string, runstore.AuditCompletionSnapshot) error
}

type AuditRunWriter interface {
	SetAuditCompletion(context.Context, string, runstore.AuditCompletionSnapshot) error
	CreateAuditRun(context.Context, runstore.CreateAuditRunParams) (runstore.WorkflowRun, error)
	GetRun(context.Context, string) (runstore.WorkflowRun, error)
	SetRunSkillSelections(context.Context, string, []agentskills.RunSkillSnapshot) error
	TransitionRun(context.Context, string, runstore.WorkflowRunState, runstore.WorkflowRunState, runstore.Reason) (runstore.WorkflowRun, error)
}

type AuditExecutionWriter interface {
	GetRunCreationIntent(context.Context, auditstore.ControllerClaim, string) (auditstore.RunCreationIntent, error)
	BindRun(context.Context, auditstore.BindRunParams) (auditstore.Execution, error)
}

// PublicTransaction supplies stores and credential validation bound to the
// same transaction; callers already hold the shared credential lifecycle guard.
type PublicTransaction func(context.Context, func(PublicRunWriter, *artifacts.Service, RuntimeCredentialValidator) error) error
type AuditTransaction func(context.Context, func(AuditRunWriter, *artifacts.Service, AuditExecutionWriter) error) error

type WorkflowResolver interface {
	ResolvePinnedRunWorkflow(context.Context, resolved.ResolvedWorkflow, resolved.CredentialLookup) (resolved.ResolvedWorkflow, error)
	ResolveProjectRunWorkflow(context.Context, string, resolved.CredentialLookup, *string) (resolved.ResolvedWorkflow, settingsstore.ModelSelectionPin, error)
}

type CredentialGuard interface {
	// WithRunCreation must hold the shared lifecycle barrier used by both LLM
	// and Runtime credential deletion. RuntimeCredentialValidator deliberately
	// performs only the lookup while this single guard is held; acquiring the
	// same read barrier recursively can deadlock behind a waiting deletion.
	WithRunCreation(context.Context, func() error) error
}

// RuntimeCredentialValidator checks that the requesting principal may pin an
// active Runtime credential of an allowed kind. A credential the principal may
// not use is reported as missing.
type RuntimeCredentialValidator interface {
	ValidateRuntimeCredentialUse(context.Context, credentials.RuntimeCredentialUser, string, ...string) error
}

type ProjectReader interface {
	Get(context.Context, string, string) (projectstore.Project, error)
}

type Options struct {
	Runs                         RunReader
	Workflows                    WorkflowResolver
	LLMCredentials               resolved.CredentialLookup
	CredentialGuard              CredentialGuard
	RuntimeCredentials           RuntimeCredentialValidator
	Projects                     ProjectReader
	PublicTransaction            PublicTransaction
	AuditTransaction             AuditTransaction
	SkillInitializationAvailable bool
	WorkerQuestionsAvailable     bool
}

type Service struct {
	runs                         RunReader
	workflows                    WorkflowResolver
	llmCredentials               resolved.CredentialLookup
	credentialGuard              CredentialGuard
	runtimeCredentials           RuntimeCredentialValidator
	projects                     ProjectReader
	publicTransaction            PublicTransaction
	auditTransaction             AuditTransaction
	skillInitializationAvailable bool
	workerQuestionsAvailable     bool
}

type PublicCreateParams struct {
	MaterialSets                 map[string][]contracts.ArtifactRef
	ExpectedModelSelectionDigest string
	requiredPlacementLabels      []string
	FindingCheck                 *contracts.FindingCheck
	// Trusted preparation expectations are not public request fields.
	PinnedWorkflow         *resolved.ResolvedWorkflow
	ExpectedWorkflowSHA256 string
	ExpectedRuntimeSHA256  string
	ExpectedSkillsSHA256   string
	OwnerID                string
	ProjectID              *string
	Workflow               string
	RuntimeLabels          []string
	MetadataLabels         runstore.RunMetadataLabels
	Parameters             map[string]string
	Inputs                 map[string]contracts.ArtifactRef
	IdempotencyKey         string
	// Only pinned submissions supply the digest of their owning operation.
	RequestDigest string
	NewRunID      func() (string, error)

	// OperationsPrincipal reports that the requesting principal holds the
	// Operations capability and may pin any Runtime credential. Otherwise a
	// Project HTTP target may pin only a credential OwnerID created.
	OperationsPrincipal bool
}

// AuditCreateParams selects the immutable accepted Task attempt. RunService
// derives all configuration and material authority from the locked owner pin.
type AuditCreateParams struct {
	TaskIDs       []string
	Claim         auditstore.ControllerClaim
	ExecutionID   string
	RequestDigest string
	NewRunID      func() (string, error)
}
type auditRunCreate struct {
	sourceWorkflows map[string]resolved.ResolvedWorkflow
	AuditCreateParams
	RequiredPlacementLabels []string
	Program                 auditcontract.Program
	Workflow                resolved.ResolvedWorkflow
	RuntimeConfig           runtimeconfig.RunSnapshot
	Skills                  []agentskills.RunSkillSnapshot
	ProjectHTTPTarget       *runtimesettings.HTTPOriginTargetRef
	Parameters              map[string]string
	Inputs                  map[string]auditstore.ExactArtifact
}

type CreateResult struct {
	Run      runstore.WorkflowRun
	Created  bool
	Replayed bool
}
