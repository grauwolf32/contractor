package public

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/grauwolf32/contractor/internal/agentskills"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/engagementcontract"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/rundeletion"
	"github.com/grauwolf32/contractor/internal/runservice"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/grauwolf32/contractor/internal/telemetry"
)

// fakePageFetch applies the bound every real store behind a public list
// applies to one page read, with that store's invalid sentinel, so a handler
// that reads more than pagelimit.MaxFetchRows fails against fakes as it does
// against PostgreSQL.
func fakePageFetch(limit int, invalid error) error {
	if !pagelimit.ValidFetch(limit) {
		return fmt.Errorf("%w: fake page read of %d rows exceeds %d", invalid, limit, pagelimit.MaxFetchRows)
	}
	return nil
}

type fakeAllocationResourceReader struct {
	items   []telemetry.AllocationResourceSummary
	byStage map[string][]telemetry.AllocationResourceSummary
}

func (f *fakeAllocationResourceReader) ListAllocationResourceHistory(
	_ context.Context, params telemetry.AllocationResourceHistoryParams,
) ([]telemetry.AllocationResourceSummary, error) {
	result := make([]telemetry.AllocationResourceSummary, 0, min(params.Limit, len(f.items)))
	for _, item := range f.items {
		if params.RunID != "" && item.RunID != params.RunID {
			continue
		}
		if params.UpperFinishedAt != nil && (item.FinishedAt.After(*params.UpperFinishedAt) ||
			item.FinishedAt.Equal(*params.UpperFinishedAt) && item.AllocationID > params.UpperAllocationID) {
			continue
		}
		if params.AfterFinishedAt != nil && (item.FinishedAt.After(*params.AfterFinishedAt) ||
			item.FinishedAt.Equal(*params.AfterFinishedAt) && item.AllocationID >= params.AfterAllocationID) {
			continue
		}
		result = append(result, item)
		if len(result) == params.Limit {
			break
		}
	}
	return result, nil
}

func (f *fakeAllocationResourceReader) ListStageAllocationResources(
	_ context.Context, _ string, ids []string,
) (map[string][]telemetry.AllocationResourceSummary, error) {
	result := make(map[string][]telemetry.AllocationResourceSummary)
	for _, id := range ids {
		result[id] = append([]telemetry.AllocationResourceSummary(nil), f.byStage[id]...)
	}
	return result, nil
}

type fakeProjectClaim struct {
	projectID string
	digest    string
}

type fakeProjectStore struct {
	mu       sync.Mutex
	projects map[string]projectstore.Project
	claims   map[string]fakeProjectClaim
	nextTime int64
}

func newFakeProjectStore() *fakeProjectStore {
	return &fakeProjectStore{
		projects: make(map[string]projectstore.Project),
		claims:   make(map[string]fakeProjectClaim),
		nextTime: time.Date(2026, 8, 29, 12, 0, 0, 0, time.UTC).UnixNano(),
	}
}

func (f *fakeProjectStore) Create(
	_ context.Context, params projectstore.CreateParams,
) (projectstore.Project, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	claimKey := params.OwnerID + "\x00" + params.IdempotencyKey
	if params.ActiveChecks == "" {
		params.ActiveChecks = contracts.ActiveChecksAutomatic
	}
	if !params.ActiveChecks.Valid() {
		return projectstore.Project{}, false, projectstore.ErrInvalid
	}
	if claim, exists := f.claims[claimKey]; exists {
		if claim.digest != params.RequestDigest {
			return projectstore.Project{}, false, contracts.ErrIdempotencyConflict
		}
		return f.projects[claim.projectID], false, nil
	}
	if !params.Kind.Valid() || strings.TrimSpace(params.Name) == "" ||
		len(params.Name) > projectstore.MaxNameBytes || len(params.Description) > projectstore.MaxDescriptionBytes {
		return projectstore.Project{}, false, projectstore.ErrInvalid
	}
	if _, exists := f.projects[params.ProjectID]; exists {
		return projectstore.Project{}, false, projectstore.ErrConflict
	}
	now := time.Unix(0, f.nextTime).UTC()
	f.nextTime++
	project := projectstore.Project{
		ProjectID: params.ProjectID, OwnerID: params.OwnerID, Kind: params.Kind,
		Name: params.Name, Description: params.Description, ActiveChecks: params.ActiveChecks,
		Lifecycle: projectstore.LifecycleActive, Revision: 1,
		CreatedAt: now, UpdatedAt: now,
	}
	f.projects[params.ProjectID] = project
	f.claims[claimKey] = fakeProjectClaim{projectID: params.ProjectID, digest: params.RequestDigest}
	return project, true, nil
}

func (f *fakeProjectStore) Get(
	_ context.Context, ownerID, projectID string,
) (projectstore.Project, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	project, exists := f.projects[projectID]
	if !exists || project.OwnerID != ownerID {
		return projectstore.Project{}, projectstore.ErrNotFound
	}
	return project, nil
}

func (f *fakeProjectStore) List(
	_ context.Context, params projectstore.ListParams,
) ([]projectstore.Project, error) {
	if err := fakePageFetch(params.Limit, projectstore.ErrInvalid); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	projects := make([]projectstore.Project, 0)
	for _, project := range f.projects {
		if project.OwnerID != params.OwnerID || params.Kind != nil && project.Kind != *params.Kind {
			continue
		}
		if params.BeforeCreatedAt != nil && !project.CreatedAt.Before(*params.BeforeCreatedAt) &&
			!(project.CreatedAt.Equal(*params.BeforeCreatedAt) && project.ProjectID < params.BeforeProjectID) {
			continue
		}
		projects = append(projects, project)
	}
	sort.Slice(projects, func(i, j int) bool {
		if projects[i].CreatedAt.Equal(projects[j].CreatedAt) {
			return projects[i].ProjectID > projects[j].ProjectID
		}
		return projects[i].CreatedAt.After(projects[j].CreatedAt)
	})
	if len(projects) > params.Limit {
		projects = projects[:params.Limit]
	}
	return projects, nil
}

func (f *fakeProjectStore) Update(
	_ context.Context, params projectstore.UpdateParams,
) (projectstore.Project, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	project, exists := f.projects[params.ProjectID]
	if !exists || project.OwnerID != params.OwnerID {
		return projectstore.Project{}, projectstore.ErrNotFound
	}
	if project.Lifecycle == projectstore.LifecycleDeleting {
		return projectstore.Project{}, projectstore.ErrDeleting
	}
	if project.Revision != params.ExpectedRevision {
		return projectstore.Project{}, projectstore.ErrPrecondition
	}
	if strings.TrimSpace(params.Name) == "" || len(params.Name) > projectstore.MaxNameBytes ||
		len(params.Description) > projectstore.MaxDescriptionBytes {
		return projectstore.Project{}, projectstore.ErrInvalid
	}
	previous := project
	if params.SetModel {
		if project.Kind != projectstore.KindProject || params.ModelID != nil && !settingsstore.ValidModelID(*params.ModelID) {
			return projectstore.Project{}, projectstore.ErrInvalid
		}
		project.ModelID = params.ModelID
	}
	project.Name, project.Description = params.Name, params.Description
	if params.ActiveChecks != nil {
		if !params.ActiveChecks.Valid() {
			return projectstore.Project{}, projectstore.ErrInvalid
		}
		project.ActiveChecks = *params.ActiveChecks
	}
	project.HTTPTarget = params.HTTPTarget.Clone()
	if reflect.DeepEqual(previous, project) {
		return project, nil
	}
	project.Revision++
	project.UpdatedAt = time.Unix(0, f.nextTime).UTC()
	f.nextTime++
	f.projects[project.ProjectID] = project
	return project, nil
}

func (f *fakeProjectStore) BeginDeletion(
	_ context.Context, params projectstore.BeginDeletionParams,
) (projectstore.Project, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	project, exists := f.projects[params.ProjectID]
	if !exists || project.OwnerID != params.OwnerID {
		return projectstore.Project{}, false, projectstore.ErrNotFound
	}
	if project.Lifecycle == projectstore.LifecycleDeleting {
		return project, false, nil
	}
	if project.Revision != params.ExpectedRevision {
		return projectstore.Project{}, false, projectstore.ErrPrecondition
	}
	now := time.Unix(0, f.nextTime).UTC()
	f.nextTime++
	project.Lifecycle = projectstore.LifecycleDeleting
	project.Deletion = &projectstore.Deletion{
		Phase: projectstore.DeletionCancelling, RequestedAt: now,
	}
	project.Revision++
	project.UpdatedAt = now
	f.projects[project.ProjectID] = project
	return project, true, nil
}

type fakeOperationsReader struct {
	mu          sync.Mutex
	snapshot    controlplane.OperationsSnapshot
	changes     []controlplane.OperationsChange
	watchers    map[uint64]chan struct{}
	nextWatcher uint64
}

type fakeSchedulerSettings struct {
	mu      sync.Mutex
	value   settingsstore.SchedulerSettings
	updates int
}

func newFakeSchedulerSettings() *fakeSchedulerSettings {
	return &fakeSchedulerSettings{value: settingsstore.SchedulerSettings{
		ModelLimits: settingsstore.ModelLimits{"*": 1}, CatalogDigest: settingsstore.CatalogFreeDigest,
		MaxConcurrentToolRuns: 2,
		Revision:              1,
		UpdatedAt:             time.Date(2026, 8, 29, 12, 0, 0, 0, time.UTC),
	}}
}

func (f *fakeSchedulerSettings) GetSchedulerSettings(
	context.Context,
) (settingsstore.SchedulerSettings, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.value, nil
}

func (f *fakeSchedulerSettings) UpdateSchedulerSettings(
	_ context.Context,
	params settingsstore.UpdateSchedulerSettingsParams,
) (settingsstore.SchedulerSettings, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !params.ModelLimits.Valid() || params.MaxConcurrentToolRuns < 1 || params.MaxConcurrentToolRuns > 32 || params.ExpectedRevision == 0 {
		return settingsstore.SchedulerSettings{}, settingsstore.ErrInvalid
	}
	if params.ExpectedRevision != f.value.Revision || params.CatalogDigest != f.value.CatalogDigest {
		return settingsstore.SchedulerSettings{}, settingsstore.ErrPrecondition
	}
	if !params.ModelLimits.SameProfiles(f.value.ModelLimits) {
		return settingsstore.SchedulerSettings{}, settingsstore.ErrInvalid
	}
	if reflect.DeepEqual(params.ModelLimits, f.value.ModelLimits) && params.MaxConcurrentToolRuns == f.value.MaxConcurrentToolRuns {
		return f.value, nil
	}
	f.value.ModelLimits = params.ModelLimits
	f.value.MaxConcurrentToolRuns = params.MaxConcurrentToolRuns
	f.value.Revision++
	f.value.UpdatedAt = f.value.UpdatedAt.Add(time.Microsecond)
	f.updates++
	return f.value, nil
}

func newFakeOperationsReader() *fakeOperationsReader {
	return &fakeOperationsReader{snapshot: controlplane.OperationsSnapshot{
		Cursor: controlplane.OperationsCursor{
			Generation: "operations-generation-test",
		},
		RuntimeAgents: []controlplane.RuntimeAgentObservation{},
		Allocations:   []controlplane.AllocationObservation{},
	}, watchers: make(map[uint64]chan struct{})}
}

func (f *fakeOperationsReader) SnapshotOperations() controlplane.OperationsSnapshot {
	f.mu.Lock()
	defer f.mu.Unlock()
	// Match the Registry's detached, sorted snapshot contract.
	data, err := json.Marshal(f.snapshot)
	if err != nil {
		panic(err)
	}
	var result controlplane.OperationsSnapshot
	if err := json.Unmarshal(data, &result); err != nil {
		panic(err)
	}
	result.Cursor = f.snapshot.Cursor
	for i := range result.RuntimeAgents {
		agent := &result.RuntimeAgents[i]
		sort.Strings(agent.SupportedRuntimes)
		sort.Strings(agent.SupportedSandboxProfiles)
		sort.Strings(agent.SupportedRuntimeAdapters)
		for j := range agent.SupportedToolsets {
			sort.Strings(agent.SupportedToolsets[j].Tools)
		}
		sort.Slice(agent.SupportedToolsets, func(i, j int) bool {
			return agent.SupportedToolsets[i].Ref < agent.SupportedToolsets[j].Ref
		})
	}
	sort.Slice(result.RuntimeAgents, func(i, j int) bool { return result.RuntimeAgents[i].InstanceID < result.RuntimeAgents[j].InstanceID })
	sort.Slice(result.Allocations, func(i, j int) bool { return result.Allocations[i].AllocationID < result.Allocations[j].AllocationID })
	return result
}

func (f *fakeOperationsReader) SnapshotOperationsPage(resource controlplane.OperationsResource, after string, fetch int) (controlplane.OperationsSnapshot, error) {
	all := f.SnapshotOperations()
	page := controlplane.OperationsSnapshot{Cursor: all.Cursor}
	switch resource {
	case controlplane.OperationsRuntimeAgent:
		i := sort.Search(len(all.RuntimeAgents), func(i int) bool { return all.RuntimeAgents[i].InstanceID > after })
		page.RuntimeAgents = all.RuntimeAgents[i:min(i+fetch, len(all.RuntimeAgents))]
	case controlplane.OperationsAllocation:
		i := sort.Search(len(all.Allocations), func(i int) bool { return all.Allocations[i].AllocationID > after })
		page.Allocations = all.Allocations[i:min(i+fetch, len(all.Allocations))]
	default:
		return page, controlplane.ErrInvalidRequest
	}
	return page, nil
}

func (f *fakeOperationsReader) set(snapshot controlplane.OperationsSnapshot) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.snapshot = snapshot
	f.changes = nil
}

func (f *fakeOperationsReader) InvalidateOperations(
	resource controlplane.OperationsResource,
	resourceID string,
) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.snapshot.Cursor.Revision++
	change := controlplane.OperationsChange{
		Cursor: f.snapshot.Cursor, Resource: resource, ResourceID: resourceID,
		OccurredAt: time.Now().UTC(),
	}
	f.changes = append(f.changes, change)
	for _, watcher := range f.watchers {
		select {
		case watcher <- struct{}{}:
		default:
		}
	}
	return nil
}

func (f *fakeOperationsReader) ReplayOperations(
	after controlplane.OperationsCursor,
) ([]controlplane.OperationsChange, controlplane.OperationsCursor, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if after.Generation != f.snapshot.Cursor.Generation {
		return nil, f.snapshot.Cursor, controlplane.ErrOperationsGeneration
	}
	if after.Revision > f.snapshot.Cursor.Revision {
		return nil, f.snapshot.Cursor, controlplane.ErrOperationsCursor
	}
	result := make([]controlplane.OperationsChange, 0)
	want := after.Revision + 1
	for _, change := range f.changes {
		if change.Cursor.Revision < want {
			continue
		}
		if change.Cursor.Revision != want {
			return nil, f.snapshot.Cursor, controlplane.ErrOperationsGap
		}
		result = append(result, change)
		want++
	}
	if want != f.snapshot.Cursor.Revision+1 {
		return nil, f.snapshot.Cursor, controlplane.ErrOperationsCursor
	}
	return result, f.snapshot.Cursor, nil
}

func (f *fakeOperationsReader) SubscribeOperations() (controlplane.OperationsCursor, <-chan struct{}, func()) {
	f.mu.Lock()
	cursor := f.snapshot.Cursor
	f.nextWatcher++
	id := f.nextWatcher
	updates := make(chan struct{}, 1)
	f.watchers[id] = updates
	f.mu.Unlock()
	var once sync.Once
	return cursor, updates, func() {
		once.Do(func() {
			f.mu.Lock()
			delete(f.watchers, id)
			close(updates)
			f.mu.Unlock()
		})
	}
}

type artifactKey struct {
	scope     artifacts.Scope
	namespace string
	name      string
}

// fakeLineageEdge is a lineage edge with the scopes it joins. The public
// handlers never read an edge's scope IDs, which are not part of a response,
// so the fake leaves them empty and matches edges by scope.
type fakeLineageEdge struct {
	edge           artifacts.LineageEdge
	source, target artifacts.Scope
}

// fakeArtifactRepository applies the binding rules of PostgresRepository that
// the public handlers depend on. It does not check that a Project and a Run
// belong together, and any Repository method it does not implement panics on
// the nil embedded interface.
type fakeArtifactRepository struct {
	artifacts.Repository
	mu         sync.Mutex
	current    map[artifactKey]artifacts.ReadResult
	historical map[artifactKey]map[string]artifacts.ReadResult
	next       int
	writes     int
	reads      int
	created    map[artifactKey]map[string]time.Time
	frozen     map[artifactKey]bool
	lineage    []fakeLineageEdge
	queryReads int
	// beforeWrite stands in for slow storage work; it sees the write context.
	beforeWrite func(context.Context) error
}

func newFakeArtifactRepository() *fakeArtifactRepository {
	return &fakeArtifactRepository{
		current: make(map[artifactKey]artifacts.ReadResult), historical: make(map[artifactKey]map[string]artifacts.ReadResult),
		created: make(map[artifactKey]map[string]time.Time), frozen: make(map[artifactKey]bool),
	}
}

func (f *fakeArtifactRepository) Write(
	ctx context.Context,
	scope artifacts.Scope,
	ref artifacts.ArtifactRef,
	payload artifacts.Payload,
	expected *string,
) (artifacts.WriteResult, error) {
	if f.beforeWrite != nil {
		if err := f.beforeWrite(ctx); err != nil {
			return artifacts.WriteResult{}, err
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.writeLocked(scope, ref, payload, expected, false)
}

func (f *fakeArtifactRepository) CreateFrozen(
	_ context.Context, scope artifacts.Scope, ref artifacts.ArtifactRef, payload artifacts.Payload,
) (artifacts.WriteResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.writeLocked(scope, ref, payload, nil, true)
}

func (f *fakeArtifactRepository) writeLocked(
	scope artifacts.Scope, ref artifacts.ArtifactRef, payload artifacts.Payload, expected *string, frozen bool,
) (artifacts.WriteResult, error) {
	f.writes++
	key := artifactKey{scope, ref.Namespace, ref.Name}
	if err := artifacts.WritePrecondition(ref, f.headLocked(key), expected); err != nil {
		return artifacts.WriteResult{}, err
	}
	if expected == nil {
		f.frozen[key] = frozen
	}
	f.next++
	revision := fmt.Sprintf("revision-%d", f.next)
	exact := artifacts.ArtifactRef{Namespace: ref.Namespace, Name: ref.Name, Revision: &revision}
	read := artifacts.ReadResult{Ref: exact, Payload: artifacts.Payload{MediaType: payload.MediaType, Data: append([]byte(nil), payload.Data...)}}
	f.current[key] = read
	if f.historical[key] == nil {
		f.historical[key] = make(map[string]artifacts.ReadResult)
	}
	f.historical[key][revision] = read
	if f.created[key] == nil {
		f.created[key] = make(map[string]time.Time)
	}
	f.created[key][revision] = time.Unix(int64(f.next), 0).UTC()
	return artifacts.WriteResult{Ref: exact, MediaType: payload.MediaType, Size: int64(len(payload.Data))}, nil
}

// headLocked is the binding's current revision and frozen flag, nil when the
// binding does not exist: what artifacts.WritePrecondition compares a write
// with, as PostgresRepository does.
func (f *fakeArtifactRepository) headLocked(key artifactKey) *artifacts.Metadata {
	current, exists := f.current[key]
	if !exists {
		return nil
	}
	return &artifacts.Metadata{Ref: current.Ref, Frozen: f.frozen[key]}
}

func (f *fakeArtifactRepository) Read(
	_ context.Context, scope artifacts.Scope, ref artifacts.ArtifactRef,
) (artifacts.ReadResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reads++
	key := artifactKey{scope, ref.Namespace, ref.Name}
	var result artifacts.ReadResult
	var ok bool
	if ref.Revision == nil {
		result, ok = f.current[key]
	} else {
		result, ok = f.historical[key][*ref.Revision]
	}
	if !ok {
		return artifacts.ReadResult{}, artifacts.ErrArtifactNotFound
	}
	result.Payload.Data = append([]byte(nil), result.Payload.Data...)
	return result, nil
}

// ListRefs pages like PostgresRepository.ListRefs, ordered by namespace and
// name with the limit applied after the keyset position.
func (f *fakeArtifactRepository) ListRefs(
	_ context.Context, scope artifacts.Scope, query artifacts.RefPageQuery,
) (artifacts.RefPage, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	result := make([]artifacts.ArtifactRef, 0)
	for key := range f.current {
		if key.scope != scope ||
			query.Namespace != nil && key.namespace != *query.Namespace ||
			query.ModelVisible && artifactpolicy.IsModelHiddenBinding(key.namespace, key.name) ||
			key.namespace < query.AfterNamespace || key.namespace == query.AfterNamespace && key.name <= query.AfterName {
			continue
		}
		result = append(result, artifacts.ArtifactRef{Namespace: key.namespace, Name: key.name})
	}
	sort.Slice(result, func(i, j int) bool {
		if result[i].Namespace == result[j].Namespace {
			return result[i].Name < result[j].Name
		}
		return result[i].Namespace < result[j].Namespace
	})
	if len(result) > query.Limit {
		return artifacts.RefPage{Refs: result[:query.Limit], More: true}, nil
	}
	return artifacts.RefPage{Refs: result}, nil
}

// Fork applies the fork rules of PostgresRepository.Fork: the source revision
// (exact, or current; the frozen current one with SourceFrozen) must exist,
// and an existing target is a conflict unless Replay returns the target the
// same source and kind created.
func (f *fakeArtifactRepository) Fork(ctx context.Context, fork artifacts.Fork) (artifacts.ForkResult, error) {
	read, err := f.Read(ctx, fork.Source, fork.SourceRef)
	if err != nil {
		return artifacts.ForkResult{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	sourceKey := artifactKey{fork.Source, fork.SourceRef.Namespace, fork.SourceRef.Name}
	if fork.SourceFrozen && (!f.frozen[sourceKey] || *f.current[sourceKey].Ref.Revision != *read.Ref.Revision) {
		return artifacts.ForkResult{}, artifacts.ErrArtifactNotFound
	}
	result := artifacts.ForkResult{SourceRef: read.Ref, MediaType: read.Payload.MediaType, Size: int64(len(read.Payload.Data))}
	key := artifactKey{fork.Target, fork.TargetRef.Namespace, fork.TargetRef.Name}
	if existing, exists := f.current[key]; exists {
		for _, recorded := range f.lineage {
			edge := recorded.edge
			if fork.Replay && edge.Kind == fork.Kind && sameExactArtifact(edge.Target, existing.Ref) &&
				sameExactArtifact(edge.Source, read.Ref) {
				result.TargetRef = existing.Ref
				return result, nil
			}
		}
		return artifacts.ForkResult{}, &artifacts.ConflictError{Ref: fork.TargetRef}
	}
	f.next++
	revision := fmt.Sprintf("revision-%d", f.next)
	result.TargetRef = artifacts.ArtifactRef{Namespace: fork.TargetRef.Namespace, Name: fork.TargetRef.Name, Revision: &revision}
	stored := artifacts.ReadResult{Ref: result.TargetRef, Payload: read.Payload}
	f.current[key] = stored
	f.historical[key] = map[string]artifacts.ReadResult{revision: stored}
	f.created[key] = map[string]time.Time{revision: time.Unix(int64(f.next), 0).UTC()}
	f.frozen[key] = fork.Frozen
	f.lineage = append(f.lineage, fakeLineageEdge{
		edge: artifacts.LineageEdge{
			Kind:        fork.Kind,
			SourceScope: fork.Source.Kind(), SourceScopeID: fork.Source.ID(),
			Source:      read.Ref,
			TargetScope: fork.Target.Kind(), TargetScopeID: fork.Target.ID(),
			Target:    result.TargetRef,
			CreatedAt: time.Unix(int64(f.next), 0).UTC(),
		},
		source: fork.Source, target: fork.Target,
	})
	return result, nil
}

func (*fakeArtifactRepository) RequireExact(context.Context, artifacts.Scope, artifacts.ArtifactRef) error {
	return nil
}

func (f *fakeArtifactRepository) Freeze(_ context.Context, scope artifacts.Scope, namespace string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	for key := range f.current {
		if key.scope == scope && key.namespace == namespace {
			f.frozen[key] = true
		}
	}
	return nil
}

func (f *fakeArtifactRepository) Metadata(
	_ context.Context, scope artifacts.Scope, ref artifacts.ArtifactRef,
) (artifacts.Metadata, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queryReads++
	return f.metadataLocked(scope, ref)
}

func (f *fakeArtifactRepository) ExactMetadata(_ context.Context, scope artifacts.Scope, refs []artifacts.ArtifactRef) ([]*artifacts.Metadata, error) {
	if err := artifacts.ValidateScope(scope); err != nil {
		return nil, err
	}
	if len(refs) > artifacts.MaxExactReadBatchSize {
		return nil, blob.ErrTooLarge
	}
	for _, ref := range refs {
		if err := ref.ValidateExact(); err != nil {
			return nil, err
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queryReads++
	result := make([]*artifacts.Metadata, len(refs))
	for i, ref := range refs {
		metadata, err := f.metadataLocked(scope, ref)
		if err == artifacts.ErrArtifactNotFound {
			continue
		}
		if err != nil {
			return nil, err
		}
		result[i] = &metadata
	}
	return result, nil
}

func (f *fakeArtifactRepository) DescribeExact(ctx context.Context, scope artifacts.Scope, refs []artifacts.ArtifactRef) ([]contracts.ExactArtifact, error) {
	values, err := f.ExactMetadata(ctx, scope, refs)
	if err != nil {
		return nil, err
	}
	result := make([]contracts.ExactArtifact, len(refs))
	for i, m := range values {
		if m == nil {
			return nil, artifacts.ErrArtifactNotFound
		}
		result[i] = m.Exact()
	}
	return result, nil
}

func (f *fakeArtifactRepository) ListMetadata(
	_ context.Context, scope artifacts.Scope, query artifacts.BindingPageQuery,
) ([]artifacts.Metadata, error) {
	if err := fakePageFetch(query.Limit, artifacts.ErrInvalidName); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queryReads++
	result := make([]artifacts.Metadata, 0)
	for key, read := range f.current {
		if key.scope != scope ||
			query.Namespace != nil && key.namespace != *query.Namespace ||
			query.ExcludeNamespace != nil && key.namespace == *query.ExcludeNamespace ||
			query.HiddenNamespace != "" && key.namespace == query.HiddenNamespace ||
			query.HiddenNamespacePrefix != "" && strings.HasPrefix(key.namespace, query.HiddenNamespacePrefix) ||
			query.ExcludeNamespacePrefix != "" && strings.HasPrefix(key.namespace, query.ExcludeNamespacePrefix) ||
			query.AfterNamespace != "" && (key.namespace < query.AfterNamespace ||
				key.namespace == query.AfterNamespace && key.name <= query.AfterName) {
			continue
		}
		metadata, _ := f.metadataLocked(scope, read.Ref)
		result = append(result, metadata)
	}
	sort.Slice(result, func(i, j int) bool {
		if result[i].Ref.Namespace == result[j].Ref.Namespace {
			return result[i].Ref.Name < result[j].Ref.Name
		}
		return result[i].Ref.Namespace < result[j].Ref.Namespace
	})
	if len(result) > query.Limit {
		result = result[:query.Limit]
	}
	return result, nil
}

func (f *fakeArtifactRepository) ListVersions(
	_ context.Context, scope artifacts.Scope, ref artifacts.ArtifactRef,
	query artifacts.VersionPageQuery,
) ([]artifacts.Metadata, error) {
	if err := fakePageFetch(query.Limit, artifacts.ErrInvalidName); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queryReads++
	key := artifactKey{scope, ref.Namespace, ref.Name}
	if _, ok := f.current[key]; !ok {
		return nil, artifacts.ErrArtifactNotFound
	}
	result := make([]artifacts.Metadata, 0, len(f.historical[key]))
	for revision := range f.historical[key] {
		exact := revision
		metadata, _ := f.metadataLocked(scope, artifacts.ArtifactRef{
			Namespace: ref.Namespace, Name: ref.Name, Revision: &exact,
		})
		if query.BeforeCreatedAt != nil && (metadata.CreatedAt.After(*query.BeforeCreatedAt) ||
			metadata.CreatedAt.Equal(*query.BeforeCreatedAt) && revision >= query.BeforeRevision) {
			continue
		}
		result = append(result, metadata)
	}
	sort.Slice(result, func(i, j int) bool {
		if result[i].CreatedAt.Equal(result[j].CreatedAt) {
			return *result[i].Ref.Revision > *result[j].Ref.Revision
		}
		return result[i].CreatedAt.After(result[j].CreatedAt)
	})
	if len(result) > query.Limit {
		result = result[:query.Limit]
	}
	return result, nil
}

func (f *fakeArtifactRepository) DescribeForkSources(_ context.Context, scope artifacts.Scope, namespace string, names []string, kind string, allowMissing bool) ([]artifacts.LineageEdge, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queryReads++
	result := make([]artifacts.LineageEdge, 0, len(names))
	for _, name := range names {
		if _, exists := f.current[artifactKey{scope, namespace, name}]; !exists {
			continue
		}
		count := 0
		var found artifacts.LineageEdge
		for _, recorded := range f.lineage {
			if recorded.target == scope && recorded.edge.Target.Namespace == namespace && recorded.edge.Target.Name == name && recorded.edge.Kind == kind {
				count++
				found = recorded.edge
			}
		}
		if count == 0 && allowMissing {
			continue
		}
		if count != 1 {
			return nil, blob.ErrIntegrity
		}
		result = append(result, found)
	}
	return result, nil
}

func (f *fakeArtifactRepository) ListLineage(
	_ context.Context, scope artifacts.Scope, ref artifacts.ArtifactRef,
	query artifacts.LineagePageQuery,
) ([]artifacts.LineageEdge, error) {
	if err := fakePageFetch(query.Limit, artifacts.ErrInvalidName); err != nil {
		return nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queryReads++
	result := make([]artifacts.LineageEdge, 0)
	for _, recorded := range f.lineage {
		edge := recorded.edge
		matchesSource := recorded.source == scope && sameExactArtifact(edge.Source, ref)
		matchesTarget := recorded.target == scope && sameExactArtifact(edge.Target, ref)
		if !matchesSource && !matchesTarget || edge.Kind == query.ExcludeKind || !fakeLineageBefore(edge, query) {
			continue
		}
		result = append(result, edge)
	}
	sort.Slice(result, func(i, j int) bool { return fakeLineageLess(result[i], result[j]) })
	if len(result) > query.Limit {
		result = result[:query.Limit]
	}
	return result, nil
}

func (f *fakeArtifactRepository) metadataLocked(
	scope artifacts.Scope, ref artifacts.ArtifactRef,
) (artifacts.Metadata, error) {
	key := artifactKey{scope, ref.Namespace, ref.Name}
	read, ok := f.current[key]
	if ref.Revision != nil {
		read, ok = f.historical[key][*ref.Revision]
	}
	if !ok || read.Ref.Revision == nil {
		return artifacts.Metadata{}, artifacts.ErrArtifactNotFound
	}
	current := f.current[key]
	digest := sha256.Sum256(read.Payload.Data)
	return artifacts.Metadata{
		Ref: read.Ref, MediaType: read.Payload.MediaType, Size: int64(len(read.Payload.Data)),
		Digest:  "sha256:" + hex.EncodeToString(digest[:]),
		Current: current.Ref.Revision != nil && *current.Ref.Revision == *read.Ref.Revision,
		Frozen:  f.frozen[key], CreatedAt: f.created[key][*read.Ref.Revision],
		StorageTimestamps: artifacts.StorageTimestamps{ScopeCreatedAt: f.created[key][*read.Ref.Revision], BlobCreatedAt: f.created[key][*read.Ref.Revision], VersionCreatedAt: f.created[key][*read.Ref.Revision], BindingUpdatedAt: f.created[key][*current.Ref.Revision]},
	}, nil
}

func sameExactArtifact(left, right artifacts.ArtifactRef) bool {
	return left.Namespace == right.Namespace && left.Name == right.Name &&
		left.Revision != nil && right.Revision != nil && *left.Revision == *right.Revision
}

func fakeLineageBefore(edge artifacts.LineageEdge, query artifacts.LineagePageQuery) bool {
	if query.BeforeCreatedAt == nil {
		return true
	}
	if edge.CreatedAt.Before(*query.BeforeCreatedAt) {
		return true
	}
	if edge.CreatedAt.After(*query.BeforeCreatedAt) {
		return false
	}
	values := []string{*edge.Target.Revision, *edge.Source.Revision, edge.Kind}
	before := []string{query.BeforeTargetRevision, query.BeforeSourceRevision, query.BeforeKind}
	for index := range values {
		if values[index] != before[index] {
			return values[index] < before[index]
		}
	}
	return false
}

func fakeLineageLess(left, right artifacts.LineageEdge) bool {
	if !left.CreatedAt.Equal(right.CreatedAt) {
		return left.CreatedAt.After(right.CreatedAt)
	}
	leftValues := []string{*left.Target.Revision, *left.Source.Revision, left.Kind}
	rightValues := []string{*right.Target.Revision, *right.Source.Revision, right.Kind}
	for index := range leftValues {
		if leftValues[index] != rightValues[index] {
			return leftValues[index] > rightValues[index]
		}
	}
	return false
}

type fakeRunStore struct {
	inputReply         func(string, string, string, runstore.InputReply) (runstore.InputAcceptance, error)
	spendRead          func(runstore.SpendQuery) (runstore.SpendOverview, error)
	failureRead        func(runstore.FailureQuery) (runstore.FailureOverview, error)
	resumptions        map[string]runstore.ResumeRunResult
	runs               map[string]runstore.WorkflowRun
	executions         map[string][]runstore.StageExecution
	allocations        map[string][]runstore.StageAllocation
	decisions          map[string][]runstore.StageTransitionDecision
	idempotencyClaims  map[string]fakeIdempotencyClaim
	eventCursors       map[string]runstore.WorkflowRunEventCursor
	runEvents          map[string][]runstore.WorkflowRunEvent
	outputPublications map[string][]runstore.RunOutputPublication
	queueControls      map[string]runstore.OwnerQueueControl
	projects           *fakeProjectStore
	pinRuntimeLabels   func(context.Context, []string) (runtimeconfig.RunSnapshot, error)
}

func (f *fakeRunStore) ResumableStage(ctx context.Context, ownerID, runID string) (*string, error) {
	run, ok := f.runs[runID]
	if !ok || run.OwnerID != ownerID {
		return nil, runstore.ErrNotFound
	}
	if run.State != runstore.RunFailed || run.PublicationMode == runstore.PublicationAuditManaged {
		return nil, nil
	}
	blocker, err := f.RunDeletionBlocker(ctx, ownerID, runID)
	if err != nil || blocker != nil {
		return nil, err
	}
	attempts := f.executions[runID]
	if len(attempts) == 0 {
		return nil, nil
	}
	last := attempts[len(attempts)-1]
	if last.State != runstore.StageFailed && last.State != runstore.StageInterrupted {
		return nil, nil
	}
	return &last.StageExecutionID, nil
}

func (f *fakeRunStore) AnswerHumanInput(_ context.Context, owner, run, key string, reply runstore.InputReply) (runstore.InputAcceptance, error) {
	if f.inputReply != nil {
		return f.inputReply(owner, run, key, reply)
	}
	return runstore.InputAcceptance{}, runstore.ErrConflict
}

func (f *fakeRunStore) ResumeFailedRun(ctx context.Context, ownerID, runID, sourceID, targetID string) (runstore.ResumeRunResult, error) {
	run, ok := f.runs[runID]
	if !ok || run.OwnerID != ownerID {
		return runstore.ResumeRunResult{}, runstore.ErrNotFound
	}
	if value, ok := f.resumptions[runID+":"+sourceID]; ok {
		return value, nil
	}
	source, err := f.ResumableStage(ctx, ownerID, runID)
	if err != nil {
		return runstore.ResumeRunResult{}, err
	}
	if source == nil || *source != sourceID {
		return runstore.ResumeRunResult{}, runstore.ErrConflict
	}
	result := runstore.ResumeRunResult{RunID: runID, SourceStageExecutionID: sourceID, StageExecutionID: targetID}
	if f.resumptions == nil {
		f.resumptions = map[string]runstore.ResumeRunResult{}
	}
	f.resumptions[runID+":"+sourceID] = result
	run.State = runstore.RunRunning
	run.FinishedAt = nil
	f.runs[runID] = run
	next := f.executions[runID][len(f.executions[runID])-1]
	next.StageExecutionID = targetID
	next.PreviousExecutionID = &sourceID
	next.Attempt++
	next.State = runstore.StagePreparing
	next.PlannerSessionID = nil
	next.PlannerInvocationID = nil
	next.TerminalAt = nil
	f.executions[runID] = append(f.executions[runID], next)
	return result, nil
}

func (f *fakeRunStore) PinRuntimeLabels(
	ctx context.Context, labels []string, requirements resolved.RuntimeRequirements,
) (runtimeconfig.RunSnapshot, error) {
	if f.pinRuntimeLabels != nil {
		return f.pinRuntimeLabels(ctx, labels)
	}
	if requirements.MCP {
		return runtimeconfig.RunSnapshot{}, runtimeconfig.ErrInvalid
	}
	// Like runtimeconfig.PinRunSnapshot, a selected label without a binding
	// is a request error.
	if len(labels) != 0 {
		return runtimeconfig.RunSnapshot{}, runtimeconfig.ErrUnknownLabel
	}
	return runtimeconfigtest.BuiltInRunSnapshot(), nil
}

type fakePlannerPlanReader struct {
	plans map[string]planner.PlannerPlanProjection
	err   error
}

func (f *fakePlannerPlanReader) LoadPlans(
	_ context.Context, identities []planner.SessionIdentity,
) (map[string]planner.PlannerPlanProjection, error) {
	if f.err != nil {
		return nil, f.err
	}
	plans := make(map[string]planner.PlannerPlanProjection)
	for _, identity := range identities {
		if plan, ok := f.plans[identity.StageExecutionID]; ok {
			plans[identity.StageExecutionID] = plan
		}
	}
	return plans, nil
}

type fakeIdempotencyClaim struct {
	runID  string
	digest string
}

func newFakeRunStore() *fakeRunStore {
	return &fakeRunStore{
		runs: make(map[string]runstore.WorkflowRun), executions: make(map[string][]runstore.StageExecution),
		allocations:        make(map[string][]runstore.StageAllocation),
		decisions:          make(map[string][]runstore.StageTransitionDecision),
		idempotencyClaims:  make(map[string]fakeIdempotencyClaim),
		eventCursors:       make(map[string]runstore.WorkflowRunEventCursor),
		runEvents:          make(map[string][]runstore.WorkflowRunEvent),
		outputPublications: make(map[string][]runstore.RunOutputPublication),
		queueControls:      make(map[string]runstore.OwnerQueueControl),
	}
}

func (f *fakeRunStore) GetOwnerQueueControl(
	_ context.Context, ownerID string,
) (runstore.OwnerQueueControl, error) {
	control, exists := f.queueControls[ownerID]
	if !exists {
		return runstore.OwnerQueueControl{OwnerID: ownerID}, nil
	}
	return control, nil
}

func (f *fakeRunStore) UpdateOwnerQueueControl(
	_ context.Context, params runstore.UpdateOwnerQueueControlParams,
) (runstore.OwnerQueueControl, error) {
	current, exists := f.queueControls[params.OwnerID]
	if !exists {
		current = runstore.OwnerQueueControl{OwnerID: params.OwnerID}
	}
	if current.Revision != params.ExpectedRevision {
		return runstore.OwnerQueueControl{}, runstore.ErrPrecondition
	}
	if current.Revision == 0 {
		current.Revision = 1
		current.Paused = params.Paused
		current.UpdatedAt = time.Unix(1, 0).UTC()
	} else if current.Paused != params.Paused {
		current.Revision++
		current.Paused = params.Paused
		current.UpdatedAt = current.UpdatedAt.Add(time.Microsecond)
	}
	f.queueControls[params.OwnerID] = current
	return current, nil
}

func (f *fakeRunStore) ListRunOutputPublications(
	_ context.Context, runID string,
) ([]runstore.RunOutputPublication, error) {
	if _, ok := f.runs[runID]; !ok {
		return nil, runstore.ErrNotFound
	}
	return append([]runstore.RunOutputPublication(nil), f.outputPublications[runID]...), nil
}

func (f *fakeRunStore) ListRuns(
	_ context.Context, params runstore.ListRunsParams,
) ([]runstore.WorkflowRunSummary, error) {
	if err := fakePageFetch(params.Limit, runstore.ErrInvalid); err != nil {
		return nil, err
	}
	selectors, err := runstore.NormalizeRunMetadataLabelSelectors(params.MetadataLabelSelectors)
	if err != nil {
		return nil, err
	}
	result := make([]runstore.WorkflowRunSummary, 0)
	for _, run := range f.runs {
		if run.OwnerID != params.OwnerID || params.State != nil && run.State != *params.State ||
			params.Lifecycle != nil && !params.Lifecycle.Includes(run.State) ||
			params.ProjectID != nil && (run.ProjectID == nil || *run.ProjectID != *params.ProjectID) {
			continue
		}
		matched := true
		for _, selector := range selectors {
			if value, present := run.MetadataLabels[selector.Key]; !present || value != selector.Value {
				matched = false
				break
			}
		}
		if !matched {
			continue
		}
		if params.BeforeCreatedAt != nil && (run.CreatedAt.After(*params.BeforeCreatedAt) ||
			run.CreatedAt.Equal(*params.BeforeCreatedAt) && run.RunID >= params.BeforeRunID) {
			continue
		}
		result = append(result, runstore.WorkflowRunSummary{
			RunID: run.RunID, ProjectID: run.ProjectID,
			WorkflowName: run.WorkflowName, WorkflowVersion: run.WorkflowVersion,
			MetadataLabels: run.MetadataLabels.Clone(),
			State:          run.State,
			CreatedAt:      run.CreatedAt, UpdatedAt: run.UpdatedAt,
			FinishedAt: run.FinishedAt,
		})
	}
	sort.Slice(result, func(i, j int) bool {
		if result[i].CreatedAt.Equal(result[j].CreatedAt) {
			return result[i].RunID > result[j].RunID
		}
		return result[i].CreatedAt.After(result[j].CreatedAt)
	})
	if len(result) > params.Limit {
		result = result[:params.Limit]
	}
	return result, nil
}

func (f *fakeRunStore) DeletableRuns(
	_ context.Context, ownerID string, runIDs []string,
) (map[string]bool, error) {
	if len(runIDs) > pagelimit.MaxRows {
		return nil, fmt.Errorf("%w: fake inspects at most one page of Runs", runstore.ErrInvalid)
	}
	result := make(map[string]bool, len(runIDs))
	for _, runID := range runIDs {
		run, ok := f.runs[runID]
		result[runID] = ok && run.OwnerID == ownerID && f.runDeletable(run)
	}
	return result, nil
}

func (f *fakeRunStore) runDeletable(run runstore.WorkflowRun) bool {
	if !runstore.RunLifecycleTerminal.Includes(run.State) {
		return false
	}
	for _, execution := range f.executions[run.RunID] {
		for _, allocation := range f.allocations[execution.StageExecutionID] {
			if allocation.ReleaseCompletedAt == nil {
				return false
			}
		}
	}
	return true
}

func (f *fakeRunStore) RunDeletionBlocker(
	_ context.Context, ownerID string, runID string,
) (*rundeletion.Reason, error) {
	run, ok := f.runs[runID]
	if !ok || run.OwnerID != ownerID {
		return nil, runstore.ErrNotFound
	}
	if !runstore.RunLifecycleTerminal.Includes(run.State) {
		reason := rundeletion.RunNotTerminal
		return &reason, nil
	}
	for _, execution := range f.executions[runID] {
		for _, allocation := range f.allocations[execution.StageExecutionID] {
			if allocation.ReleaseCompletedAt == nil {
				reason := rundeletion.AllocationReleasePending
				return &reason, nil
			}
		}
	}
	return nil, nil
}

func (f *fakeRunStore) DeleteReleasedTerminalRun(
	_ context.Context, ownerID string, runID string,
) error {
	run, ok := f.runs[runID]
	if !ok || run.OwnerID != ownerID {
		return runstore.ErrNotFound
	}
	if !runstore.RunLifecycleTerminal.Includes(run.State) {
		return &rundeletion.NotDeletableError{
			RunID: runID, Reason: rundeletion.RunNotTerminal,
		}
	}
	for _, execution := range f.executions[runID] {
		for _, allocation := range f.allocations[execution.StageExecutionID] {
			if allocation.ReleaseCompletedAt == nil {
				return &rundeletion.NotDeletableError{
					RunID: runID, Reason: rundeletion.AllocationReleasePending,
				}
			}
		}
	}
	for _, execution := range f.executions[runID] {
		delete(f.allocations, execution.StageExecutionID)
	}
	delete(f.executions, runID)
	delete(f.decisions, runID)
	delete(f.eventCursors, runID)
	delete(f.runEvents, runID)
	delete(f.outputPublications, runID)
	for key, claim := range f.idempotencyClaims {
		if claim.runID == runID {
			delete(f.idempotencyClaims, key)
		}
	}
	delete(f.runs, runID)
	return nil
}

func (f *fakeRunStore) ListRunQueue(
	ctx context.Context, params runstore.ListRunQueueParams,
) ([]runstore.WorkflowRunQueueItem, error) {
	if err := fakePageFetch(params.Limit, runstore.ErrInvalid); err != nil {
		return nil, err
	}
	result := make([]runstore.WorkflowRunQueueItem, 0)
	for _, run := range f.runs {
		if run.OwnerID != params.OwnerID ||
			!runstore.RunLifecycleActive.Includes(run.State) || (params.AwaitingInput && !run.AwaitingInput) ||
			params.State != nil && run.State != *params.State {
			continue
		}
		if params.AfterCreatedAt != nil && (run.CreatedAt.Before(*params.AfterCreatedAt) ||
			run.CreatedAt.Equal(*params.AfterCreatedAt) && run.RunID <= params.AfterRunID) {
			continue
		}
		item := runstore.WorkflowRunQueueItem{
			AwaitingInput: run.AwaitingInput,
			RunID:         run.RunID, ProjectID: run.ProjectID,
			WorkflowName: run.WorkflowName, WorkflowVersion: run.WorkflowVersion,
			MetadataLabels: run.MetadataLabels.Clone(), State: run.State,
			EventCursor: runstore.WorkflowRunEventCursor{
				Generation: "events-" + run.RunID,
			},
			CreatedAt: run.CreatedAt, UpdatedAt: run.UpdatedAt,
		}
		if run.AwaitingInput {
			expires := run.UpdatedAt.Add(time.Hour)
			item.InputExpiresAt = &expires
		}
		if cursor, ok := f.eventCursors[run.RunID]; ok {
			item.EventCursor = cursor
		}
		if run.ProjectID != nil {
			if f.projects == nil {
				continue
			}
			project, err := f.projects.Get(ctx, run.OwnerID, *run.ProjectID)
			if err != nil {
				continue
			}
			item.ProjectName = project.Name
			item.ProjectKind = string(project.Kind)
		}
		if params.Membership != nil {
			switch *params.Membership {
			case runstore.RunQueueStandalone:
				if run.ProjectID != nil {
					continue
				}
			case runstore.RunQueueProject:
				if item.ProjectKind != string(projectstore.KindProject) {
					continue
				}
			case runstore.RunQueueEvaluation:
				if item.ProjectKind != string(projectstore.KindEvaluation) {
					continue
				}
			default:
				return nil, runstore.ErrInvalid
			}
		}
		result = append(result, item)
	}
	sort.Slice(result, func(i, j int) bool {
		if result[i].CreatedAt.Equal(result[j].CreatedAt) {
			return result[i].RunID < result[j].RunID
		}
		return result[i].CreatedAt.Before(result[j].CreatedAt)
	})
	if len(result) > params.Limit {
		result = result[:params.Limit]
	}
	return result, nil
}

func (f *fakeRunStore) CreateRun(_ context.Context, params runstore.CreateRunParams) (runstore.WorkflowRun, error) {
	if len(params.EngagementCredentialIDs) > engagementcontract.MaxIdentities {
		return runstore.WorkflowRun{}, runstore.ErrInvalid
	}
	previous := ""
	for _, id := range params.EngagementCredentialIDs {
		ref := runtimesettings.RuntimeCredentialRef{CredentialID: id, Kind: runtimesettings.RuntimeCredentialTargetBearer}
		if ref.Validate() != nil || id <= previous {
			return runstore.WorkflowRun{}, runstore.ErrInvalid
		}
		previous = id
	}

	if contracts.ValidatePlacementLabels(params.RequiredPlacementLabels) != nil {
		return runstore.WorkflowRun{}, runstore.ErrInvalid
	}
	if derived, err := params.MetadataLabels.PlacementRequirements(); err != nil || !slices.Equal(derived, params.RequiredPlacementLabels) {
		return runstore.WorkflowRun{}, runstore.ErrInvalid
	}
	if _, exists := f.runs[params.RunID]; exists {
		return runstore.WorkflowRun{}, runstore.ErrConflict
	}
	run := runstore.WorkflowRun{
		RunID: params.RunID, OwnerID: params.OwnerID,
		ProjectID:    params.ProjectID,
		WorkflowName: params.WorkflowName, WorkflowVersion: params.WorkflowVersion,
		WorkflowSchemaVersion: params.WorkflowSchemaVersion, WorkflowSnapshot: params.WorkflowSnapshot,
		Parameters:     clone.Map(params.Parameters),
		MetadataLabels: params.MetadataLabels.Clone(),
		RuntimeLabels:  params.RuntimeConfig.ExplicitLabels(), RuntimeConfig: params.RuntimeConfig,
		RequiredPlacementLabels: append([]string{}, params.RequiredPlacementLabels...),
		ProjectHTTPTarget:       params.ProjectHTTPTarget.Clone(),
		EngagementCredentialIDs: append([]string{}, params.EngagementCredentialIDs...),
		State:                   runstore.RunInitializing, CreatedAt: time.Now(), UpdatedAt: time.Now(),
	}
	f.runs[params.RunID] = cloneFakeWorkflowRun(run)
	return cloneFakeWorkflowRun(run), nil
}

func (f *fakeRunStore) CreateRunIdempotent(
	ctx context.Context,
	params runstore.CreateRunIdempotentParams,
) (runstore.WorkflowRun, bool, error) {
	if contracts.ValidatePlacementLabels(params.RequiredPlacementLabels) != nil {
		return runstore.WorkflowRun{}, false, runstore.ErrInvalid
	}
	if derived, err := params.MetadataLabels.PlacementRequirements(); err != nil || !slices.Equal(derived, params.RequiredPlacementLabels) {
		return runstore.WorkflowRun{}, false, runstore.ErrInvalid
	}
	key := params.OwnerID + "\x00" + params.IdempotencyKey
	if existing, ok := f.idempotencyClaims[key]; ok {
		if existing.digest != params.RequestDigest {
			return runstore.WorkflowRun{}, false, contracts.ErrIdempotencyConflict
		}
		run, err := f.GetRun(ctx, existing.runID)
		return run, false, err
	}
	run, err := f.CreateRun(ctx, params.CreateRunParams)
	if err != nil {
		return runstore.WorkflowRun{}, false, err
	}
	f.idempotencyClaims[key] = fakeIdempotencyClaim{runID: run.RunID, digest: params.RequestDigest}
	return run, true, nil
}

func (f *fakeRunStore) SetRunSkillSelections(
	_ context.Context,
	runID string,
	skills []agentskills.RunSkillSnapshot,
) error {
	run, ok := f.runs[runID]
	if !ok {
		return runstore.ErrNotFound
	}
	if run.State != runstore.RunInitializing || len(run.SkillSnapshot) != 0 {
		return runstore.ErrConflict
	}
	run.SkillSnapshot = append([]agentskills.RunSkillSnapshot(nil), skills...)
	run.StateReason = runstore.Reason{Code: runstore.SkillInitializationPendingReason}
	f.runs[runID] = run
	return nil
}

func (f *fakeRunStore) LookupRunIdempotency(
	ctx context.Context, ownerID, idempotencyKey, requestDigest string,
) (runstore.WorkflowRun, bool, error) {
	existing, ok := f.idempotencyClaims[ownerID+"\x00"+idempotencyKey]
	if !ok {
		return runstore.WorkflowRun{}, false, nil
	}
	if existing.digest != requestDigest {
		return runstore.WorkflowRun{}, false, contracts.ErrIdempotencyConflict
	}
	run, err := f.GetRun(ctx, existing.runID)
	return run, err == nil, err
}

func (f *fakeRunStore) GetRun(_ context.Context, runID string) (runstore.WorkflowRun, error) {
	run, ok := f.runs[runID]
	if !ok {
		return runstore.WorkflowRun{}, runstore.ErrNotFound
	}
	return cloneFakeWorkflowRun(run), nil
}

func cloneFakeWorkflowRun(run runstore.WorkflowRun) runstore.WorkflowRun {
	run.EngagementCredentialIDs = append([]string{}, run.EngagementCredentialIDs...)
	if run.ProjectID != nil {
		projectID := *run.ProjectID
		run.ProjectID = &projectID
	}
	run.ProjectHTTPTarget = run.ProjectHTTPTarget.Clone()
	run.MetadataLabels = run.MetadataLabels.Clone()
	run.RuntimeConfig.Labels = append([]runtimeconfig.PinnedLabel{}, run.RuntimeConfig.Labels...)
	run.RuntimeConfig.LLMCredentialIDs = append([]string{}, run.RuntimeConfig.LLMCredentialIDs...)
	run.RuntimeConfig.RuntimeCredentialIDs = append([]string{}, run.RuntimeConfig.RuntimeCredentialIDs...)
	run.RuntimeLabels = append([]string{}, run.RuntimeLabels...)
	run.RequiredPlacementLabels = append([]string{}, run.RequiredPlacementLabels...)
	run.Parameters = clone.Map(run.Parameters)
	return run
}

func (f *fakeRunStore) TransitionRun(
	_ context.Context,
	runID string,
	expected runstore.WorkflowRunState,
	next runstore.WorkflowRunState,
	reason runstore.Reason,
) (runstore.WorkflowRun, error) {
	if err := runstore.ValidateRunTransition(expected, next); err != nil {
		return runstore.WorkflowRun{}, err
	}
	run, ok := f.runs[runID]
	if !ok {
		return runstore.WorkflowRun{}, runstore.ErrNotFound
	}
	if run.State != expected {
		return runstore.WorkflowRun{}, runstore.ErrConflict
	}
	run.State = next
	run.StateReason = reason
	f.runs[runID] = run
	return run, nil
}

func (f *fakeRunStore) RequestRunCancellation(
	_ context.Context,
	runID string,
	cancellation runstore.WorkflowRunCancellation,
) (runstore.WorkflowRun, error) {
	run, ok := f.runs[runID]
	if !ok {
		return runstore.WorkflowRun{}, runstore.ErrNotFound
	}
	if run.State == runstore.RunInitializing || run.State == runstore.RunPending || run.State == runstore.RunRunning || run.State == runstore.RunWaiting {
		version := contracts.APIVersion
		run.State = runstore.RunCancelling
		run.StateReason = runstore.Reason{Code: runstore.CancellationUserRequested}
		run.CancellationSchemaVersion = &version
		run.Cancellation = &cancellation
		f.runs[runID] = run
	}
	return run, nil
}

func (f *fakeRunStore) ListStageExecutions(_ context.Context, runID string) ([]runstore.StageExecution, error) {
	return append([]runstore.StageExecution(nil), f.executions[runID]...), nil
}

func (f *fakeRunStore) ListStageAllocationsBatch(
	_ context.Context, stageExecutionIDs []string,
) (map[string][]runstore.StageAllocation, error) {
	allocations := make(map[string][]runstore.StageAllocation)
	for _, id := range stageExecutionIDs {
		if len(f.allocations[id]) != 0 {
			allocations[id] = append([]runstore.StageAllocation(nil), f.allocations[id]...)
		}
	}
	return allocations, nil
}

func (f *fakeRunStore) ListStageTransitionDecisions(
	_ context.Context, runID string,
) ([]runstore.StageTransitionDecision, error) {
	return append([]runstore.StageTransitionDecision(nil), f.decisions[runID]...), nil
}

func (f *fakeRunStore) GetRunEventCursor(
	_ context.Context, runID string,
) (runstore.WorkflowRunEventCursor, error) {
	if _, ok := f.runs[runID]; !ok {
		return runstore.WorkflowRunEventCursor{}, runstore.ErrNotFound
	}
	if cursor, ok := f.eventCursors[runID]; ok {
		return cursor, nil
	}
	return runstore.WorkflowRunEventCursor{Generation: "events-test", Sequence: 0}, nil
}

func (f *fakeRunStore) ListRunEvents(
	_ context.Context,
	runID string,
	afterSequence int64,
	limit int,
) (runstore.WorkflowRunEventPage, error) {
	page := runstore.WorkflowRunEventPage{Events: make([]runstore.WorkflowRunEvent, 0, limit)}
	for _, event := range f.runEvents[runID] {
		if event.SequenceNumber <= afterSequence {
			continue
		}
		if len(page.Events) == limit {
			page.More = true
			break
		}
		page.Events = append(page.Events, event)
	}
	return page, nil
}

type fakeUnitOfWork struct {
	runs      *fakeRunStore
	artifacts *artifacts.Service
	calls     int
}

func (f *fakeUnitOfWork) Do(ctx context.Context, fn func(RunWriter, *artifacts.Service, runservice.RuntimeCredentialValidator) error) error {
	f.calls++
	return fn(f.runs, f.artifacts, &fakeRuntimeCredentialManagement{})
}

var _ artifacts.Repository = (*fakeArtifactRepository)(nil)
var _ RunReader = (*fakeRunStore)(nil)
var _ RunWriter = (*fakeRunStore)(nil)
var _ UnitOfWork = (*fakeUnitOfWork)(nil)

func (f *fakeRunStore) RunFailures(_ context.Context, q runstore.FailureQuery) (runstore.FailureOverview, error) {
	if f.failureRead != nil {
		return f.failureRead(q)
	}
	zero := "0"
	value := runstore.FailureOverview{Spend: runstore.FailureSpend{Amount: &zero, Basis: "none"}, Causes: []runstore.FailureCause{}, Items: []runstore.FailedRun{}, Projects: []runstore.FailureProject{}}
	for i := 1 - q.Days; i <= 0; i++ {
		value.Daily = append(value.Daily, runstore.FailureDay{Day: q.AsOf.AddDate(0, 0, i).Format(time.DateOnly)})
	}
	return value, nil
}

func (f *fakeRunStore) RunSpend(_ context.Context, q runstore.SpendQuery) (runstore.SpendOverview, error) {
	if f.spendRead != nil {
		return f.spendRead(q)
	}
	zero := "0"
	empty := runstore.SpendTotals{Amount: &zero, CompleteAmount: "0", PricedCalls: "0"}
	value := runstore.SpendOverview{Current: empty, Previous: empty, Failed: empty, Selection: empty, Projects: []runstore.FailureProject{}, Items: []runstore.SpendRow{}}
	for i := 1 - q.Days; i <= 0; i++ {
		value.Daily = append(value.Daily, runstore.SpendDay{Day: q.End.AddDate(0, 0, i).Format(time.DateOnly), Amount: &zero, Previous: &zero, Succeeded: &zero, Failed: &zero, Cancelled: &zero})
	}
	return value, nil
}

func (f *fakeRunStore) RunPerformance(_ context.Context, q runstore.PerformanceQuery) (runstore.PerformanceOverview, error) {
	v := runstore.PerformanceOverview{Projects: []runstore.FailureProject{}, Items: []runstore.TimingRow{}}
	for i := 1 - q.Days; i <= 0; i++ {
		v.Daily = append(v.Daily, runstore.TimingDay{Day: q.End.AddDate(0, 0, i).Format(time.DateOnly)})
	}
	return v, nil
}

func (f *fakeRunStore) CheckModelSelection(context.Context, string, *string, settingsstore.ModelSelectionPin) error {
	return nil
}
