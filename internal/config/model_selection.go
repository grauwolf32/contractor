package config

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"reflect"
	"strconv"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/securefile"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

// ModelChoice describes a deployed immutable route and the compatible role policies.
// Digest identifies operator metadata, never an observed provider weights revision.
type ModelChoice struct {
	ID                  string            `json:"id" strictjson:"required"`
	Digest              string            `json:"digest" strictjson:"required"`
	UpstreamModel       string            `json:"upstreamModel" strictjson:"required"`
	ContextWindowTokens int               `json:"contextWindowTokens" strictjson:"required"`
	MaxOutputTokens     int               `json:"maxOutputTokens" strictjson:"required"`
	Policies            map[string]string `json:"policies" strictjson:"required"`
}

// Routes include non-selectable inference sources and stay out of public ModelChoice.
type inferenceRoute struct {
	Profile string `json:"profile" strictjson:"required"`
	Role    string `json:"role" strictjson:"required"`
	Policy  string `json:"policy" strictjson:"required"`
}

type modelChoiceCatalog struct {
	InferenceRoutes  map[string]inferenceRoute         `json:"inferenceRoutes" strictjson:"required"`
	SchemaVersion    string                            `json:"schemaVersion" strictjson:"required"`
	InitialSelection settingsstore.ModelSelectionValue `json:"initialSelection" strictjson:"required"`
	Models           []ModelChoice                     `json:"models" strictjson:"required"`
}

type ModelSelectionStore interface {
	InitializeModelSelection(context.Context, settingsstore.ModelSelectionValue) (settingsstore.ModelSelectionSettings, error)
	GetModelSelection(context.Context) (settingsstore.ModelSelectionSettings, error)
	UpdateModelSelection(context.Context, settingsstore.ModelSelectionValue, uint64) (settingsstore.ModelSelectionSettings, error)
}

type deploymentModelSelection struct {
	catalog     modelChoiceCatalog
	fingerprint string
	store       ModelSelectionStore
}

// ModelSelectionInfo is the server-confirmed Operations view. An absent compiled
// catalog disables this optional deployment facility without inventing a model.
type ModelSelectionInfo struct {
	Configured    bool                               `json:"configured"`
	Models        []ModelChoice                      `json:"models"`
	Selection     *settingsstore.ModelSelectionValue `json:"selection,omitempty"`
	Revision      string                             `json:"revision,omitempty"`
	CatalogDigest string                             `json:"catalogDigest,omitempty"`
	UpdatedAt     *time.Time                         `json:"updatedAt,omitempty"`
}

var modelRoles = []string{"planner", "worker", "summarizer", "audit_completion_worker"}

func readModelChoiceCatalog(root string, snapshot *Snapshot) (*deploymentModelSelection, error) {
	data, err := securefile.ReadBeneath(root, "model-selection.json", 1<<20)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read model-choice catalog: %w", err)
	}
	var catalog modelChoiceCatalog
	if err := strictjson.Decode(data, &catalog); err != nil {
		return nil, fmt.Errorf("decode model-choice catalog: %w", err)
	}
	if catalog.SchemaVersion != "2" || len(catalog.Models) == 0 || len(catalog.Models) > 32 {
		return nil, fmt.Errorf("invalid model-choice catalog bounds or schema")
	}
	current := &deploymentModelSelection{catalog: catalog}
	seen := map[string]ModelChoice{}
	policies := map[string]bool{}
	for _, model := range catalog.Models {
		if seen[model.ID].ID != "" || (settingsstore.ModelSelectionValue{DefaultModel: model.ID, Roles: map[string]string{}}).Validate() != nil {
			return nil, fmt.Errorf("invalid or duplicate model choice")
		}
		seen[model.ID] = model
		hash, err := hex.DecodeString(strings.TrimPrefix(model.Digest, "sha256:"))
		if err != nil || len(hash) != sha256.Size || model.Digest != "sha256:"+hex.EncodeToString(hash) {
			return nil, fmt.Errorf("invalid model profile digest")
		}
		if len(model.Policies) == 0 || len(model.Policies) > 4 || model.UpstreamModel == "" || len(model.UpstreamModel) > 160 || model.ContextWindowTokens <= 0 || model.ContextWindowTokens > contracts.MaxModelContextTokens || model.MaxOutputTokens <= 0 || model.MaxOutputTokens >= model.ContextWindowTokens {
			return nil, fmt.Errorf("invalid model choice capabilities")
		}
		for role, selector := range model.Policies {
			if !isModelRole(role) || policies[selector] {
				return nil, fmt.Errorf("invalid or duplicate model role policy")
			}
			policies[selector] = true
		}
	}
	if len(catalog.InferenceRoutes) == 0 || len(catalog.InferenceRoutes) > len(seen)*5 {
		return nil, fmt.Errorf("invalid model route count")
	}
	compactors := map[string]bool{}
	standards := map[string]bool{}
	for alias, route := range catalog.InferenceRoutes {
		model, ok := seen[route.Profile]
		if !ok || route.Policy == "" {
			return nil, fmt.Errorf("unknown inference route profile or policy")
		}
		if route.Role == "compactor" {
			if compactors[route.Profile] || policies[route.Policy] {
				return nil, fmt.Errorf("duplicate compactor route")
			}
			compactors[route.Profile] = true
		} else if model.Policies[route.Role] != route.Policy || !policies[route.Policy] {
			return nil, fmt.Errorf("inference route disagrees with role policy")
		}
		delete(policies, route.Policy)
		policy, err := snapshot.ModelPolicy(route.Policy)
		if err != nil {
			return nil, err
		}
		prefix := model.UpstreamModel + "@" + strings.TrimPrefix(model.Digest, "sha256:")[:16] + "/"
		if policy.ContextWindowTokens != model.ContextWindowTokens || policy.MaxOutputTokens > model.MaxOutputTokens || policy.Model != alias || !strings.HasPrefix(alias, prefix) {
			return nil, fmt.Errorf("model choice capability or route does not match policy")
		}
		key := route.Role + "@" + policy.Ref.Version
		standard, err := snapshot.ModelPolicy(key)
		if err != nil {
			return nil, err
		}
		standards[key] = true
		if !sameModelBudget(standard, policy) {
			return nil, fmt.Errorf("model choice budget differs from standard policy %s", key)
		}
		switch route.Role {
		case "planner":
			err = resolved.ValidatePlannerModelPolicy(policy)
		case "summarizer":
			err = policy.ValidateForWorkerSummarizer()
		case "compactor":
			err = policy.ValidateForCompactor()
		default:
			err = policy.ValidateForWorker(true)
		}
		if err != nil {
			return nil, err
		}
	}
	if len(policies) != 0 {
		return nil, fmt.Errorf("incomplete model route inventory")
	}
	for key, policy := range snapshot.policies {
		if _, ok := catalog.InferenceRoutes[policy.Model]; !ok && !standards[key] && policy.Ref.PolicyID != "summarizer" && policy.Ref.PolicyID != "compactor" {
			return nil, fmt.Errorf("model policy %s has no deployed inference route", key)
		}
	}
	if err := current.validate(catalog.InitialSelection); err != nil {
		return nil, err
	}
	// Bootstrap edits do not invalidate operator revisions.
	catalog.InitialSelection = settingsstore.ModelSelectionValue{}
	canonical, err := json.Marshal(catalog)
	if err != nil {
		return nil, err
	}
	digest := sha256.Sum256(canonical)
	current.fingerprint = "sha256:" + hex.EncodeToString(digest[:])
	return current, nil
}

func sameModelBudget(a, b contracts.ResolvedModelPolicy) bool {
	return a.MaxModelCalls == b.MaxModelCalls && a.MaxOutputTokens == b.MaxOutputTokens &&
		a.MaxToolCalls == b.MaxToolCalls && a.MaxWorkerCalls == b.MaxWorkerCalls &&
		a.MaxTotalTokens == b.MaxTotalTokens && reflect.DeepEqual(a.Temperature, b.Temperature)
}

// ValidateModelChoiceCatalog validates the optional compiled operator artifact
// against the same immutable policies the Server will execute.
func ValidateModelChoiceCatalog(root string, snapshot *Snapshot) error {
	_, err := readModelChoiceCatalog(root, snapshot)
	return err
}

func isModelRole(role string) bool {
	switch role {
	case "planner", "worker", "summarizer", "audit_completion_worker":
		return true
	}
	return false
}

// The Assistant is a consumer of existing Worker routes. A selection does
// not introduce a new Gateway alias, inference budget or deployment policy.
func policyRole(role string) string {
	if role == "assistant" {
		return "worker"
	}
	return role
}

func (m *deploymentModelSelection) selected(value settingsstore.ModelSelectionValue, role string) (ModelChoice, error) {
	id := value.DefaultModel
	if override, ok := value.Roles[role]; ok {
		id = override
	}
	for _, model := range m.catalog.Models {
		if model.ID == id && model.Policies[policyRole(role)] != "" {
			return model, nil
		}
	}
	return ModelChoice{}, settingsstore.ErrModelSelectionInvalid
}

func (m *deploymentModelSelection) validate(value settingsstore.ModelSelectionValue) error {
	if err := value.Validate(); err != nil {
		return err
	}
	knownDefault := false
	for _, model := range m.catalog.Models {
		if model.ID == value.DefaultModel {
			knownDefault = true
			break
		}
	}
	if value.Roles["assistant"] != "" {
		if _, err := m.selected(value, "assistant"); err != nil {
			return err
		}
	}
	if !knownDefault {
		return settingsstore.ErrModelSelectionInvalid
	}
	for _, role := range modelRoles {
		if role == "summarizer" && value.Roles[role] == "" {
			continue
		}
		if _, err := m.selected(value, role); err != nil {
			return err
		}
	}
	return nil
}

// ConfigureModelSelection is called once before serving. PostgreSQL initializes
// an absent setting only; the compiled selection never overrides a saved choice.
func (m *Manager) ConfigureModelSelection(ctx context.Context, store ModelSelectionStore) error {
	selection, err := readModelChoiceCatalog(m.operatorRoot, m.Snapshot())
	if err != nil {
		return err
	}
	// Validate both the reloaded union and the proposed publication against the
	// same immutable inventory. A bootstrap edit alone preserves the digest.
	m.rootChecks = append(m.rootChecks, OperatorRootCheck{
		Subject: "deployment inference routes",
		Check:   func(string) error { return nil },
		AfterLoad: func(snapshot *Snapshot) error {
			next, err := readModelChoiceCatalog(m.operatorRoot, snapshot)
			if err != nil {
				return err
			}
			if (next == nil) != (selection == nil) || (next != nil && next.fingerprint != selection.fingerprint) {
				return fmt.Errorf("deployment model catalog changed during publication")
			}
			return nil
		},
	})
	if selection == nil {
		return nil
	}
	if store == nil {
		return fmt.Errorf("model selection store is required")
	}
	selection.store = store
	saved, err := store.InitializeModelSelection(ctx, selection.catalog.InitialSelection)
	if err != nil {
		return err
	}
	if err := selection.validate(saved.Value); err != nil {
		return fmt.Errorf("saved model selection is not deployed: %w", err)
	}
	m.modelSelection = selection
	return nil
}

func (m *deploymentModelSelection) info(saved settingsstore.ModelSelectionSettings) ModelSelectionInfo {
	models := make([]ModelChoice, len(m.catalog.Models))
	for i, model := range m.catalog.Models {
		model.Policies = maps.Clone(model.Policies)
		models[i] = model
	}
	value := saved.Value.Clone()
	updated := saved.UpdatedAt
	return ModelSelectionInfo{Configured: true, Models: models, Selection: &value, Revision: strconv.FormatUint(saved.Revision, 10), CatalogDigest: m.fingerprint, UpdatedAt: &updated}
}

// ValidateDefault uses the same complete default requirements as creation.
func (v ModelSelectionInfo) ValidateDefault(id string) error {
	if !v.Configured {
		return settingsstore.ErrModelSelectionInvalid
	}
	selection := deploymentModelSelection{catalog: modelChoiceCatalog{Models: v.Models}}
	return selection.validate(settingsstore.ModelSelectionValue{DefaultModel: id, Roles: map[string]string{}})
}

func (m *Manager) GetModelSelection(ctx context.Context) (ModelSelectionInfo, error) {
	if m.modelSelection == nil {
		return ModelSelectionInfo{Models: []ModelChoice{}}, nil
	}
	saved, err := m.modelSelection.store.GetModelSelection(ctx)
	if err != nil {
		return ModelSelectionInfo{}, err
	}
	if err := m.modelSelection.validate(saved.Value); err != nil {
		return ModelSelectionInfo{}, err
	}
	return m.modelSelection.info(saved), nil
}

func (m *Manager) ReplaceModelSelection(ctx context.Context, value settingsstore.ModelSelectionValue, revision uint64, catalogDigest string) (ModelSelectionInfo, error) {
	selection := m.modelSelection
	if selection == nil {
		return ModelSelectionInfo{}, settingsstore.ErrModelSelectionInvalid
	}
	if selection.fingerprint != catalogDigest {
		return ModelSelectionInfo{}, settingsstore.ErrPrecondition
	}
	if err := selection.validate(value); err != nil {
		return ModelSelectionInfo{}, err
	}
	saved, err := selection.store.UpdateModelSelection(ctx, value, revision)
	if err != nil {
		return ModelSelectionInfo{}, err
	}
	return selection.info(saved), nil
}

type modelDefaults struct {
	roles   map[string]contracts.ResolvedModelPolicy
	project bool
	pin     settingsstore.ModelSelectionPin
}

func (selection *deploymentModelSelection) defaults(ctx context.Context, snapshot *Snapshot, id *string, modeled bool, workflowName string) (modelDefaults, error) {
	var d modelDefaults
	if !modeled {
		return d, nil
	}
	if selection == nil {
		if id != nil {
			return d, settingsstore.ErrModelSelectionInvalid
		}
		d.pin.CatalogDigest = settingsstore.CatalogFreeDigest
		return d, nil
	}
	d.pin.CatalogDigest = selection.fingerprint
	var value settingsstore.ModelSelectionValue
	if id != nil {
		d.project = true
		value = settingsstore.ModelSelectionValue{DefaultModel: *id, Roles: map[string]string{}}
	} else {
		saved, err := selection.store.GetModelSelection(ctx)
		if err != nil {
			return d, fmt.Errorf("%w: %w", settingsstore.ErrModelSelectionRead, err)
		}
		d.pin.ServerRevision = saved.Revision
		value = saved.Value
	}
	if err := selection.validate(value); err != nil {
		return d, err
	}
	d.roles = make(map[string]contracts.ResolvedModelPolicy, 4)
	for _, role := range modelRoles {
		if role == "summarizer" && value.Roles[role] == "" {
			continue
		}
		// Only Assistant messages capture this override. A pinned Project
		// has an empty role map, so its explicit choice always wins.
		if role == "worker" && workflowName == "assistant-chat" && value.Roles["assistant"] != "" {
			role = "assistant"
		}
		model, err := selection.selected(value, role)
		if err != nil {
			return d, err
		}
		policy, err := snapshot.ModelPolicy(model.Policies[policyRole(role)])
		if err != nil {
			return d, err
		}
		d.roles[role] = policy
	}
	return d, nil
}

func applyModelDefaults(workflow *resolved.ResolvedWorkflow, defaults modelDefaults) {
	for name, stage := range workflow.Stages {
		modeled := stage.ExecutionConfig.Planner != nil
		for _, binding := range stage.Agents {
			if !binding.Template.IsToolWorker() {
				modeled = true
				break
			}
		}
		if !modeled {
			continue
		}
		stage.ProjectModelDefaults = defaults.project
		stage.ModelDefaults = nil
		if len(defaults.roles) > 0 {
			stage.ModelDefaults = make(map[string]contracts.ResolvedModelPolicy, len(defaults.roles))
		}
		for role, policy := range defaults.roles {
			stage.ModelDefaults[role] = policy.Clone()
		}
		resolved.ApplyStageModelDefaults(&stage)
		resolved.ApplyStageAuxiliaryModels(&stage)
		workflow.Stages[name] = stage
	}
}

// New Audit drafts pin the same defaults once across the entire program.
// A child Run only consumes the resulting immutable Workflow closure.
func (m *Manager) ResolveAuditProfile(ctx context.Context, raw string) (auditprofile.PinnedProgram, error) {
	p, _, err := m.ResolveProjectAuditProfile(ctx, raw, nil)
	return p, err
}

func (s *Snapshot) ResolveAuditProfile(ctx context.Context, raw string) (auditprofile.PinnedProgram, error) {
	p, _, err := s.ResolveProjectAuditProfile(ctx, raw, nil)
	return p, err
}

func (m *Manager) ResolveProjectAuditProfile(ctx context.Context, raw string, id *string) (auditprofile.PinnedProgram, settingsstore.ModelSelectionPin, error) {
	return m.Snapshot().resolveProjectAuditProfile(ctx, raw, id, m.modelSelection)
}

func (s *Snapshot) ResolveProjectAuditProfile(ctx context.Context, raw string, id *string) (auditprofile.PinnedProgram, settingsstore.ModelSelectionPin, error) {
	return s.resolveProjectAuditProfile(ctx, raw, id, nil)
}

func (s *Snapshot) resolveProjectAuditProfile(ctx context.Context, raw string, id *string, selection *deploymentModelSelection) (auditprofile.PinnedProgram, settingsstore.ModelSelectionPin, error) {
	profile, err := s.AuditProfile(raw)
	if err != nil {
		return profile, settingsstore.ModelSelectionPin{}, err
	}
	modeled := false
	for _, binding := range profile.Workflows {
		if resolved.WorkflowLaneClass(binding) == resolved.LaneClassModel {
			modeled = true
			break
		}
	}
	defaults, err := selection.defaults(ctx, s, id, modeled, "")
	if err != nil {
		return profile, defaults.pin, err
	}
	for role, binding := range profile.Workflows {
		applyModelDefaults(&binding, defaults)
		if err := resolved.ValidateWorkflowExecutionConfigs(binding); err != nil {
			return profile, defaults.pin, err
		}
		if err := resolved.ResolveEscalationVariants(&binding); err != nil {
			return profile, defaults.pin, err
		}
		profile.Workflows[role] = binding
	}
	profile.Ref.Digest, err = profile.Digest()
	return profile, defaults.pin, err
}

// ModelInventory projects the very same catalog used to resolve execution
// defaults. Inference route metadata never enters the public choice list.
func (m *Manager) ModelInventory() settingsstore.ModelInventory {
	return m.modelSelection.inventory()
}

func (*Snapshot) ModelInventory() settingsstore.ModelInventory {
	return (*deploymentModelSelection)(nil).inventory()
}

// OfflineModels keeps an offline check tied to a single validated catalog.
type OfflineModels struct {
	Inventory settingsstore.ModelInventory
	selection *deploymentModelSelection
	snapshot  *Snapshot
}

func ReadOfflineModels(root string, snapshot *Snapshot) (OfflineModels, error) {
	current, err := readModelChoiceCatalog(root, snapshot)
	if err != nil {
		return OfflineModels{}, err
	}
	return OfflineModels{current.inventory(), current, snapshot}, nil
}

func (m OfflineModels) ValidateSelection(value settingsstore.ModelSelectionValue) error {
	if m.selection == nil {
		return settingsstore.ErrModelSelectionInvalid
	}
	return m.selection.validate(value)
}

// ValidateWorkflow checks immutable dependencies without resolving credentials
// or applying new defaults. Include every possible escalation route.
func (m OfflineModels) ValidateWorkflow(w resolved.ResolvedWorkflow) error {
	if err := m.snapshot.validatePinnedWorkflow(w); err != nil {
		return err
	}
	missing := false
	check := func(alias, _ string) {
		if m.Inventory.Profile(alias) == "" {
			missing = true
		}
	}
	for _, stage := range w.Stages {
		stage.ExecutionConfig.VisitModelRoutes(check)
		for _, transition := range stage.On.Actions() {
			if esc := transition.Action.Escalate; esc != nil {
				esc.ExecutionConfig.Effective.VisitModelRoutes(check)
			}
		}
	}
	if missing {
		return fmt.Errorf("required inference route is unavailable")
	}
	return nil
}

func (m OfflineModels) ValidateAudit(ctx context.Context, profile auditprofile.PinnedProgram) error {
	if _, err := m.snapshot.ResolvePinnedAuditProfile(ctx, profile); err != nil {
		return err
	}
	for _, w := range profile.Workflows {
		if err := m.ValidateWorkflow(w); err != nil {
			return err
		}
	}
	return nil
}

func (selection *deploymentModelSelection) inventory() settingsstore.ModelInventory {
	if selection == nil {
		return settingsstore.ModelInventory{Digest: settingsstore.CatalogFreeDigest, Defaults: settingsstore.ModelLimits{"*": 1}}
	}
	i := settingsstore.ModelInventory{Digest: selection.fingerprint, Defaults: settingsstore.ModelLimits{}, Aliases: map[string]string{}}
	for alias, r := range selection.catalog.InferenceRoutes {
		i.Defaults[r.Profile] = 1
		i.Aliases[alias] = r.Profile
	}
	return i
}
