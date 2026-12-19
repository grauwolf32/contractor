package controlplane

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"sort"
	"strconv"
	"sync"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/telemetry"
)

const (
	maximumOperationsItems = 10_000
	operationsHistoryLimit = 255
)

type SlotState string

const (
	SlotIdle     SlotState = "idle"
	SlotReserved SlotState = "reserved"
	SlotBusy     SlotState = "busy"
	SlotDraining SlotState = "draining"
	SlotFenced   SlotState = "fenced"
)

type AllocationAuthoritativePhase string

const (
	AllocationPreparing  AllocationAuthoritativePhase = "preparing"
	AllocationActive     AllocationAuthoritativePhase = "active"
	AllocationFinalizing AllocationAuthoritativePhase = "finalizing"
	AllocationAborting   AllocationAuthoritativePhase = "aborting"
	AllocationReleasing  AllocationAuthoritativePhase = "releasing"
)

type AllocationObservedPhase string

const (
	AllocationObservedAbsent   AllocationObservedPhase = "absent"
	AllocationObservedPrepared AllocationObservedPhase = "prepared"
	AllocationObservedDraining AllocationObservedPhase = "draining"
	AllocationObservedFenced   AllocationObservedPhase = "fenced"
)

type SafeReason struct {
	Code      string `json:"code"`
	Retryable bool   `json:"retryable"`
}

// MetricsSummary is the only Runtime report projection retained by the live
// Control Plane registry. It deliberately has no participant IDs, tool names,
// arguments, messages, provider fields, or URLs.
type MetricsSummary struct {
	ReportsComplete bool  `json:"reportsComplete"`
	ModelCalls      int64 `json:"modelCalls"`
	InputTokens     int64 `json:"inputTokens"`
	OutputTokens    int64 `json:"outputTokens"`
	TotalTokens     int64 `json:"totalTokens"`
	ToolCalls       int64 `json:"toolCalls"`
	ToolFailures    int64 `json:"toolFailures"`
	ErrorCount      int64 `json:"errorCount"`
	Truncated       bool  `json:"truncated"`
}

// AllocationExecutionConfig contains only exact, non-secret refs. It is
// captured with the reservation so Operations never reconstructs authority
// from a mutable configuration catalog.
type AllocationExecutionConfig struct {
	ModelPolicy contracts.ModelPolicyRef       `json:"modelPolicy,omitzero"`
	LLMGateway  llmgateway.LLMGatewayConfigRef `json:"llmGateway,omitzero"`
	Credential  *llmgateway.LLMCredentialRef   `json:"credential,omitempty"`
}

func (c AllocationExecutionConfig) Validate() error {
	if c == (AllocationExecutionConfig{}) {
		return nil
	}
	if err := c.ModelPolicy.ValidateRef(); err != nil {
		return fmt.Errorf("invalid allocation ModelPolicy ref: %w", err)
	}
	if err := c.LLMGateway.ValidateRef(); err != nil {
		return fmt.Errorf("invalid allocation LLMGatewayConfig ref: %w", err)
	}
	if c.Credential != nil {
		if err := c.Credential.Validate(); err != nil {
			return fmt.Errorf("invalid allocation credential ref: %w", err)
		}
	}
	return nil
}

type OperationsCursor struct {
	Generation string `json:"generation"`
	Revision   uint64 `json:"-"`
}

type OperationsResource string

const (
	OperationsRuntimeAgent      OperationsResource = "runtimeAgent"
	OperationsAllocation        OperationsResource = "allocation"
	OperationsConfiguration     OperationsResource = "configuration"
	OperationsCredential        OperationsResource = "credential"
	OperationsSchedulerSettings OperationsResource = "schedulerSettings"
	OperationsModelSelection    OperationsResource = "modelSelection"
)

// OperationsChange is a reduced process-local invalidation. SnapshotOperations
// remains authoritative; the change only identifies a query family to refresh
// at one exact cursor revision.
type OperationsChange struct {
	Cursor     OperationsCursor
	Resource   OperationsResource
	ResourceID string
	OccurredAt time.Time
}

func (c OperationsCursor) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Generation string `json:"generation"`
		Revision   string `json:"revision"`
	}{Generation: c.Generation, Revision: strconv.FormatUint(c.Revision, 10)})
}

type RuntimeAgentObservation struct {
	PlacementLabels             []string                         `json:"placementLabels,omitempty"`
	InstanceID                  string                           `json:"instanceId"`
	SoftwareVersion             string                           `json:"softwareVersion"`
	SupportedRuntimes           []string                         `json:"supportedRuntimes"`
	SupportedToolsets           []RuntimeToolsetCapability       `json:"supportedToolsets"`
	SupportedSandboxProfiles    []string                         `json:"supportedSandboxProfiles"`
	SupportedRuntimeAdapters    []string                         `json:"supportedRuntimeAdapters"`
	WorkspaceCapabilities       *contracts.WorkspaceCapabilities `json:"workspaceCapabilities,omitempty"`
	ObservedState               control.AgentObservedState       `json:"observedState"`
	State                       SlotState                        `json:"state"`
	AllocationSlots             int                              `json:"allocationSlots"`
	AvailableSlots              int                              `json:"availableSlots"`
	BusySlots                   int                              `json:"busySlots"`
	ReservedSlots               int                              `json:"reservedSlots"`
	DrainingSlots               int                              `json:"drainingSlots"`
	FencedSlots                 int                              `json:"fencedSlots"`
	ObservedAllocations         []control.ObservedAllocation     `json:"observedAllocations"`
	AuthoritativeAllocationIDs  []string                         `json:"authoritativeAllocationIds"`
	PendingReleaseAllocationIDs []string                         `json:"pendingReleaseAllocationIds"`
	LastAcceptedHeartbeat       *time.Time                       `json:"lastAcceptedHeartbeat,omitempty"`
	ConfirmedLeaseUntil         *time.Time                       `json:"confirmedLeaseUntil,omitempty"`
	ReconciliationReason        *SafeReason                      `json:"reconciliationReason,omitempty"`
}

type RuntimeToolsetCapability struct {
	AllocationDiscovery bool     `json:"allocationDiscovery,omitempty"`
	Ref                 string   `json:"ref"`
	Tools               []string `json:"tools"`
}

type AllocationObservation struct {
	AllocationID           string                       `json:"allocationId"`
	RunID                  string                       `json:"runId"`
	StageExecutionID       string                       `json:"stageExecutionId"`
	RuntimeAgentInstanceID string                       `json:"runtimeAgentInstanceId"`
	LogicalWorker          string                       `json:"logicalWorker"`
	AgentTemplate          contracts.AgentTemplateRef   `json:"agentTemplate"`
	ExecutionConfig        AllocationExecutionConfig    `json:"executionConfig"`
	AuthoritativePhase     AllocationAuthoritativePhase `json:"authoritativePhase"`
	ObservedPhase          AllocationObservedPhase      `json:"observedPhase"`
	Reason                 *SafeReason                  `json:"reason,omitempty"`
	Metrics                MetricsSummary               `json:"metrics"`
	ExhaustedDimension     *string                      `json:"exhaustedDimension,omitempty"`
}

type OperationsSnapshot struct {
	Cursor        OperationsCursor          `json:"cursor"`
	RuntimeAgents []RuntimeAgentObservation `json:"runtimeAgents"`
	Allocations   []AllocationObservation   `json:"allocations"`
}

func (s OperationsSnapshot) Validate() error {
	if !contracts.ValidResourceID(s.Cursor.Generation) ||
		len(s.RuntimeAgents) > maximumOperationsItems || len(s.Allocations) > maximumOperationsItems {
		return fmt.Errorf("invalid Operations cursor or collection bound")
	}
	seenAgents := make(map[string]struct{}, len(s.RuntimeAgents))
	for _, agent := range s.RuntimeAgents {
		if err := agent.Validate(); err != nil {
			return err
		}
		if _, duplicate := seenAgents[agent.InstanceID]; duplicate {
			return fmt.Errorf("duplicate Runtime Agent observation")
		}
		seenAgents[agent.InstanceID] = struct{}{}
	}
	seenAllocations := make(map[string]struct{}, len(s.Allocations))
	for _, allocation := range s.Allocations {
		if err := allocation.Validate(); err != nil {
			return err
		}
		if _, duplicate := seenAllocations[allocation.AllocationID]; duplicate {
			return fmt.Errorf("duplicate allocation observation")
		}
		seenAllocations[allocation.AllocationID] = struct{}{}
	}
	return nil
}

func (o RuntimeAgentObservation) Validate() error {
	if err := contracts.ValidatePlacementLabels(o.PlacementLabels); err != nil {
		return err
	}
	if !contracts.ValidResourceID(o.InstanceID) ||
		len(o.SoftwareVersion) > 128 || !contracts.ValidVersion(o.SoftwareVersion) || o.LastAcceptedHeartbeat != nil &&
		o.LastAcceptedHeartbeat.IsZero() || o.ConfirmedLeaseUntil != nil && o.ConfirmedLeaseUntil.IsZero() {
		return fmt.Errorf("invalid Runtime Agent observation identity or time")
	}
	if err := validateRuntimeCapabilities(o); err != nil {
		return err
	}
	switch o.ObservedState {
	case control.AgentIdle, control.AgentAllocated, control.AgentDraining, control.AgentFenced:
	default:
		return fmt.Errorf("invalid Runtime Agent observed state")
	}
	switch o.State {
	case SlotIdle, SlotReserved, SlotBusy, SlotDraining, SlotFenced:
	default:
		return fmt.Errorf("invalid Runtime Agent slot state")
	}
	if o.AllocationSlots < 1 || o.AllocationSlots > control.MaxAllocationSlots || o.AvailableSlots < 0 || o.AvailableSlots > o.AllocationSlots || len(o.ObservedAllocations) > o.AllocationSlots {
		return fmt.Errorf("invalid Runtime capacity")
	}
	if o.BusySlots < 0 || o.ReservedSlots < 0 || o.DrainingSlots < 0 || o.FencedSlots < 0 || o.AvailableSlots+o.BusySlots+o.ReservedSlots+o.DrainingSlots+o.FencedSlots != o.AllocationSlots {
		return fmt.Errorf("inconsistent Runtime capacity counts")
	}
	for _, ids := range [][]string{o.AuthoritativeAllocationIDs, o.PendingReleaseAllocationIDs} {
		if ids == nil || len(ids) > o.AllocationSlots {
			return fmt.Errorf("invalid allocation identities")
		}
		seen := make(map[string]struct{}, len(ids))
		for _, id := range ids {
			if !contracts.ValidResourceID(id) {
				return fmt.Errorf("invalid allocation identity")
			}
			if _, duplicate := seen[id]; duplicate {
				return fmt.Errorf("duplicate allocation identity")
			}
			seen[id] = struct{}{}
		}
	}
	if err := (control.AgentHeartbeat{APIVersion: contracts.APIVersion, InstanceID: o.InstanceID, HeartbeatSeq: 1, ObservedState: o.ObservedState, Allocations: o.ObservedAllocations}).Validate(); err != nil {
		return err
	}
	if o.ReconciliationReason != nil && !validSafeReason(*o.ReconciliationReason) {
		return fmt.Errorf("invalid Runtime Agent reconciliation reason")
	}
	return nil
}

// validateRuntimeCapabilities applies the registration capability rules of
// contracts/control, so every accepted registration can be shown. Its errors
// never echo a value.
func validateRuntimeCapabilities(observation RuntimeAgentObservation) error {
	if len(observation.SupportedRuntimes) == 0 ||
		len(observation.SupportedRuntimes) > control.MaxRuntimeCapabilityRefs ||
		len(observation.SupportedSandboxProfiles) == 0 ||
		len(observation.SupportedSandboxProfiles) > control.MaxRuntimeCapabilityRefs ||
		len(observation.SupportedToolsets) > control.MaxRuntimeCapabilityRefs ||
		len(observation.SupportedRuntimeAdapters) > control.MaxRuntimeCapabilityRefs {
		return fmt.Errorf("invalid Runtime Agent capability collection bound")
	}
	if !validUniqueCapabilityRefs(observation.SupportedRuntimes) ||
		!validUniqueCapabilityRefs(observation.SupportedSandboxProfiles) ||
		!validUniqueCapabilityRefs(observation.SupportedRuntimeAdapters) {
		return fmt.Errorf("invalid or duplicate Runtime Agent capability ref")
	}
	if observation.WorkspaceCapabilities != nil && observation.WorkspaceCapabilities.Validate() != nil {
		return fmt.Errorf("invalid Runtime Agent workspace capability")
	}
	seenToolsets := make(map[string]struct{}, len(observation.SupportedToolsets))
	for _, capability := range observation.SupportedToolsets {
		if control.ValidateToolsetCapability(capability.Ref, capability.Tools, capability.AllocationDiscovery) != nil {
			return fmt.Errorf("invalid Runtime Agent Toolset capability")
		}
		if _, duplicate := seenToolsets[capability.Ref]; duplicate {
			return fmt.Errorf("duplicate Runtime Agent Toolset capability ref")
		}
		seenToolsets[capability.Ref] = struct{}{}
	}
	return nil
}

func validUniqueCapabilityRefs(values []string) bool {
	seen := make(map[string]struct{}, len(values))
	for _, value := range values {
		if !control.ValidRuntimeCapabilityRef(value) {
			return false
		}
		if _, duplicate := seen[value]; duplicate {
			return false
		}
		seen[value] = struct{}{}
	}
	return true
}

func (o AllocationObservation) Validate() error {
	for _, value := range []string{
		o.AllocationID, o.RunID, o.StageExecutionID, o.RuntimeAgentInstanceID,
	} {
		if !contracts.ValidResourceID(value) {
			return fmt.Errorf("invalid allocation observation identity")
		}
	}
	if !contracts.ValidName(o.LogicalWorker) ||
		o.AgentTemplate.ValidateRef() != nil || o.ExecutionConfig.Validate() != nil ||
		!validAllocationPhase(o.AuthoritativePhase) || !validObservedPhase(o.ObservedPhase) ||
		o.Reason != nil && !validSafeReason(*o.Reason) || !validMetricsSummary(o.Metrics) ||
		o.ExhaustedDimension != nil && !validExhaustedDimension(*o.ExhaustedDimension) {
		return fmt.Errorf("invalid allocation observation body")
	}
	return nil
}

type storedReservation struct {
	reservation        Reservation
	activated          bool
	writeGate          *sync.RWMutex
	loss               *AllocationLoss
	phase              AllocationAuthoritativePhase
	reason             *SafeReason
	metrics            MetricsSummary
	exhaustedDimension *string
}

// SnapshotOperations returns a mutex-consistent, caller-owned deep snapshot.
// Agents, allocations, and their capability lists are in canonical order.
func (r *InMemoryRegistry) SnapshotOperations() OperationsSnapshot {
	r.mu.Lock()
	defer r.mu.Unlock()

	return OperationsSnapshot{
		Cursor:        r.operationsCursorLocked(),
		RuntimeAgents: r.agentPageLocked("", len(r.agents)),
		Allocations:   r.allocationPageLocked("", len(r.allocations)),
	}
}

// SnapshotOperationsPage projects only the requested live page. Both cursor
// and rows belong to one revision, but an older page may still supply after.
func (r *InMemoryRegistry) SnapshotOperationsPage(resource OperationsResource, after string, fetch int) (OperationsSnapshot, error) {
	if !pagelimit.ValidFetch(fetch) {
		return OperationsSnapshot{}, ErrInvalidRequest
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	result := OperationsSnapshot{Cursor: r.operationsCursorLocked()}
	switch resource {
	case OperationsRuntimeAgent:
		result.RuntimeAgents = r.agentPageLocked(after, fetch)
	case OperationsAllocation:
		result.Allocations = r.allocationPageLocked(after, fetch)
	default:
		return OperationsSnapshot{}, ErrInvalidRequest
	}
	return result, nil
}

func (r *InMemoryRegistry) operationsCursorLocked() OperationsCursor {
	return OperationsCursor{Generation: r.operationsGeneration, Revision: r.operationsRevision}
}

func orderedAfter[T any](keys *[]string, items map[string]T, after string) []string {
	if *keys == nil {
		*keys = slices.Sorted(maps.Keys(items))
	}
	ids := *keys
	return ids[sort.Search(len(ids), func(i int) bool { return ids[i] > after }):]
}

func (r *InMemoryRegistry) agentPageLocked(after string, fetch int) []RuntimeAgentObservation {
	ids := orderedAfter(&r.agentKeys, r.agents, after)
	result := make([]RuntimeAgentObservation, 0, min(fetch, len(ids)))
	for _, id := range ids {
		entry := r.agents[id]
		if entry.superseded && len(entry.allocationIDs) == 0 {
			continue
		}
		result = append(result, r.runtimeObservation(entry))
		if len(result) == fetch {
			break
		}
	}
	return result
}

func (r *InMemoryRegistry) allocationPageLocked(after string, fetch int) []AllocationObservation {
	ids := orderedAfter(&r.allocationKeys, r.allocations, after)
	result := make([]AllocationObservation, min(fetch, len(ids)))
	for i := range result {
		result[i] = allocationObservation(r.allocations[ids[i]], r.agents)
	}
	return result
}

// ReplayOperations returns every retained change strictly after the supplied
// cursor. This ring is deliberately not an audit log; callers must fetch a new
// REST snapshot for every cursor error.
func (r *InMemoryRegistry) ReplayOperations(
	after OperationsCursor,
) ([]OperationsChange, OperationsCursor, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	current := OperationsCursor{Generation: r.operationsGeneration, Revision: r.operationsRevision}
	if after.Generation != r.operationsGeneration {
		return nil, current, ErrOperationsGeneration
	}
	if after.Revision > r.operationsRevision {
		return nil, current, ErrOperationsCursor
	}
	if after.Revision == r.operationsRevision {
		return []OperationsChange{}, current, nil
	}
	want := after.Revision + 1
	history := &r.operationsHistory
	if history.len() == 0 || history.at(0).Cursor.Revision > want {
		return nil, current, ErrOperationsCursor
	}
	result := make([]OperationsChange, 0, r.operationsRevision-after.Revision)
	for index := range history.len() {
		change := history.at(index)
		if change.Cursor.Revision < want {
			continue
		}
		if change.Cursor.Revision != want {
			return nil, current, ErrOperationsGap
		}
		result = append(result, change)
		want++
	}
	if want != r.operationsRevision+1 {
		return nil, current, ErrOperationsGap
	}
	return result, current, nil
}

// SubscribeOperations registers a watcher and captures its starting cursor
// under the same lock. ReplayOperations closes every race and detects dropped
// hints, so producers never wait for readers.
func (r *InMemoryRegistry) SubscribeOperations() (OperationsCursor, <-chan struct{}, func()) {
	r.mu.Lock()
	cursor := OperationsCursor{Generation: r.operationsGeneration, Revision: r.operationsRevision}
	r.nextOperationsWatcher++
	id := r.nextOperationsWatcher
	updates := make(chan struct{}, 1)
	r.operationsWatchers[id] = updates
	r.mu.Unlock()
	var once sync.Once
	cancel := func() {
		once.Do(func() {
			r.mu.Lock()
			delete(r.operationsWatchers, id)
			close(updates)
			r.mu.Unlock()
		})
	}
	return cursor, updates, cancel
}

func (r *InMemoryRegistry) InvalidateOperations(
	resource OperationsResource,
	resourceID string,
) error {
	if !validOperationsResource(resource) ||
		resourceID != "" && !contracts.ValidResourceID(resourceID) ||
		(resource == OperationsSchedulerSettings || resource == OperationsModelSelection) && resourceID != "" {
		return ErrInvalidRequest
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.recordOperationsChangeLocked(resource, resourceID)
	return nil
}

func (r *InMemoryRegistry) recordOperationsChangeLocked(
	resource OperationsResource,
	resourceID string,
) {
	r.operationsRevision++
	change := OperationsChange{
		Cursor: OperationsCursor{
			Generation: r.operationsGeneration,
			Revision:   r.operationsRevision,
		},
		Resource: resource, ResourceID: resourceID,
		OccurredAt: r.now().UTC().Round(0),
	}
	r.operationsHistory.append(change)
	for _, watcher := range r.operationsWatchers {
		select {
		case watcher <- struct{}{}:
		default:
		}
	}
}

// operationsChanges holds the latest operationsHistoryLimit typed Operations
// invalidations, oldest first (LIM-API-7). The array is part of the registry,
// so appending never allocates: at capacity an append overwrites the oldest
// change in place instead of copying the retained history.
type operationsChanges struct {
	entries [operationsHistoryLimit]OperationsChange
	start   int
	count   int
}

func (c *operationsChanges) append(change OperationsChange) {
	if c.count < len(c.entries) {
		c.entries[(c.start+c.count)%len(c.entries)] = change
		c.count++
		return
	}
	c.entries[c.start] = change
	c.start = (c.start + 1) % len(c.entries)
}

func (c *operationsChanges) len() int { return c.count }

// at returns the index-th retained change, oldest first.
func (c *operationsChanges) at(index int) OperationsChange {
	return c.entries[(c.start+index)%len(c.entries)]
}

func validOperationsResource(resource OperationsResource) bool {
	switch resource {
	case OperationsRuntimeAgent, OperationsAllocation, OperationsConfiguration, OperationsCredential,
		OperationsSchedulerSettings, OperationsModelSelection:
		return true
	default:
		return false
	}
}

func (r *InMemoryRegistry) SetAllocationPhase(
	allocationID string,
	phase AllocationAuthoritativePhase,
	reason *SafeReason,
) error {
	if !validAllocationPhase(phase) || reason != nil && !validSafeReason(*reason) {
		return ErrInvalidRequest
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	stored, ok := r.allocations[allocationID]
	if !ok {
		return ErrAllocationNotFound
	}
	if !validPhaseTransition(stored.phase, phase) {
		return ErrInvalidRequest
	}
	if stored.phase == phase && (reason == nil || stored.reason != nil && *stored.reason == *reason) {
		return nil
	}
	stored.phase = phase
	if reason != nil {
		stored.reason = cloneSafeReason(reason)
	}
	r.allocations[allocationID] = stored
	r.recordOperationsChangeLocked(OperationsAllocation, allocationID)
	return nil
}

func (r *InMemoryRegistry) RecordAllocationReport(
	allocationID string,
	report reporting.AllocationFinalReport,
) error {
	if report.AllocationID != allocationID || report.Validate() != nil {
		return ErrInvalidRequest
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	stored, ok := r.allocations[allocationID]
	if !ok {
		return ErrAllocationNotFound
	}
	stored.metrics = summarizeAllocationReport(report)
	stored.exhaustedDimension = nil
	if report.Worker.Metrics.WorkerBudget != nil && report.Worker.Metrics.WorkerBudget.Exhausted != nil {
		value := *report.Worker.Metrics.WorkerBudget.Exhausted
		stored.exhaustedDimension = &value
	}
	if existing := r.allocations[allocationID]; existing.metrics == stored.metrics &&
		equalOptionalString(existing.exhaustedDimension, stored.exhaustedDimension) {
		return nil
	}
	r.allocations[allocationID] = stored
	r.recordOperationsChangeLocked(OperationsAllocation, allocationID)
	return nil
}

func (r *InMemoryRegistry) runtimeObservation(entry *agentEntry) RuntimeAgentObservation {
	result := RuntimeAgentObservation{
		PlacementLabels:          append([]string{}, entry.registration.PlacementLabels...),
		InstanceID:               entry.registration.InstanceID,
		SoftwareVersion:          entry.registration.SoftwareVersion,
		SupportedRuntimes:        append([]string{}, entry.registration.SupportedRuntimes...),
		SupportedToolsets:        make([]RuntimeToolsetCapability, len(entry.registration.SupportedToolsets)),
		SupportedSandboxProfiles: append([]string{}, entry.registration.SupportedSandboxProfiles...),
		SupportedRuntimeAdapters: control.RuntimeAdapterCapabilityProjection(entry.registration),
		WorkspaceCapabilities:    cloneWorkspaceCapabilities(entry.registration.WorkspaceCapabilities),
		ObservedState:            entry.registration.ObservedState,
		State:                    slotState(entry),
		AllocationSlots:          entry.registration.AllocationSlots, AvailableSlots: entry.availableSlots(),
		ObservedAllocations:        append([]control.ObservedAllocation{}, entry.registration.Allocations...),
		AuthoritativeAllocationIDs: entry.authoritativeIDs(), PendingReleaseAllocationIDs: make([]string, 0, len(entry.releaseAcks)),
	}
	if result.State == SlotFenced {
		result.FencedSlots = result.AllocationSlots
	} else {
		occupied := make(map[string]struct{}, result.AllocationSlots)
		for id := range entry.allocationIDs {
			occupied[id] = struct{}{}
			stored := r.allocations[id]
			state, present := entry.registration.ObservedAllocation(id)
			switch {
			case stored.loss != nil || stored.reservation.Grant.WriteFenced || state == control.AgentFenced:
				result.FencedSlots++
			case state == control.AgentDraining:
				result.DrainingSlots++
			case present && state == control.AgentAllocated:
				result.BusySlots++
			default:
				result.ReservedSlots++
			}
		}
		for id := range entry.releaseAcks {
			if _, exists := occupied[id]; !exists && len(occupied) < result.AllocationSlots {
				occupied[id] = struct{}{}
				result.DrainingSlots++
			}
		}
		for _, item := range entry.registration.Allocations {
			if _, exists := occupied[item.AllocationID]; !exists && len(occupied) < result.AllocationSlots {
				occupied[item.AllocationID] = struct{}{}
				result.DrainingSlots++
			}
		}
		if result.AvailableSlots == 0 && len(occupied) < result.AllocationSlots {
			result.FencedSlots += result.AllocationSlots - len(occupied)
		}
	}
	for id := range entry.releaseAcks {
		result.PendingReleaseAllocationIDs = append(result.PendingReleaseAllocationIDs, id)
	}
	slices.Sort(result.PendingReleaseAllocationIDs)
	for index, capability := range entry.registration.SupportedToolsets {
		result.SupportedToolsets[index] = RuntimeToolsetCapability{
			Ref: capability.Ref, Tools: append([]string{}, capability.Tools...), AllocationDiscovery: capability.AllocationDiscovery,
		}
	}
	// Registration normalization already canonicalizes every capability list.
	if !entry.lastAcceptedHeartbeatAt.IsZero() {
		accepted := entry.lastAcceptedHeartbeatAt
		result.LastAcceptedHeartbeat = &accepted
	}
	if !entry.confirmedLeaseExpiresAt.IsZero() {
		confirmed := entry.confirmedLeaseExpiresAt
		result.ConfirmedLeaseUntil = &confirmed
	}
	if entry.reconciliationRequired {
		code := "reconciliation_required"
		if entry.leaseExpired {
			code = string(LossControlLeaseExpired)
		}
		result.ReconciliationReason = &SafeReason{Code: code, Retryable: true}
	}
	return result
}

func cloneWorkspaceCapabilities(
	source *contracts.WorkspaceCapabilities,
) *contracts.WorkspaceCapabilities {
	if source == nil {
		return nil
	}
	result := *source
	result.Modes = append([]contracts.WorkspaceMode{}, source.Modes...)
	return &result
}

func allocationObservation(
	stored storedReservation,
	agents map[string]*agentEntry,
) AllocationObservation {
	reservation := stored.reservation
	result := AllocationObservation{
		AllocationID:           reservation.Grant.AllocationID,
		RunID:                  reservation.Grant.RunID,
		StageExecutionID:       reservation.Grant.StageExecutionID,
		RuntimeAgentInstanceID: reservation.Grant.RuntimeInstanceID,
		LogicalWorker:          reservation.Grant.LogicalAgentName,
		AgentTemplate:          reservation.AgentTemplate.Ref,
		ExecutionConfig:        cloneAllocationExecutionConfig(reservation.ExecutionConfig),
		AuthoritativePhase:     stored.phase,
		ObservedPhase:          AllocationObservedAbsent,
		Reason:                 cloneSafeReason(stored.reason),
		Metrics:                stored.metrics,
		ExhaustedDimension:     clone.Pointer(stored.exhaustedDimension),
	}
	if entry, ok := agents[reservation.Grant.RuntimeInstanceID]; ok {
		result.ObservedPhase = observedAllocationPhase(entry, reservation.Grant.AllocationID)
	}
	if stored.loss != nil {
		result.Reason = &SafeReason{Code: string(stored.loss.Reason), Retryable: true}
	}
	return result
}

func slotState(entry *agentEntry) SlotState {
	if entry.confirmedLeaseDeadline == 0 || entry.leaseExpired || entry.superseded || entry.principalMissing || entry.predecessors != nil || entry.registration.ObservedState == control.AgentFenced {
		return SlotFenced
	}
	for _, item := range entry.registration.Allocations {
		if entry.owns(item.AllocationID) && item.ObservedState == control.AgentAllocated {
			return SlotBusy
		}
	}
	if len(entry.releaseAcks) != 0 || entry.reconciliationRequired || entry.registration.ObservedState == control.AgentDraining {
		return SlotDraining
	}
	if len(entry.allocationIDs) != 0 {
		return SlotReserved
	}
	return SlotIdle
}

func observedAllocationPhase(entry *agentEntry, allocationID string) AllocationObservedPhase {
	if entry.registration.ObservedState == control.AgentFenced {
		return AllocationObservedFenced
	}
	state, present := entry.registration.ObservedAllocation(allocationID)
	if !present {
		return AllocationObservedAbsent
	}
	switch state {
	case control.AgentAllocated:
		return AllocationObservedPrepared
	case control.AgentDraining:
		return AllocationObservedDraining
	case control.AgentFenced:
		return AllocationObservedFenced
	default:
		return AllocationObservedAbsent
	}
}

func validAllocationPhase(phase AllocationAuthoritativePhase) bool {
	switch phase {
	case AllocationPreparing, AllocationActive, AllocationFinalizing, AllocationAborting, AllocationReleasing:
		return true
	default:
		return false
	}
}

func validObservedPhase(phase AllocationObservedPhase) bool {
	switch phase {
	case AllocationObservedAbsent, AllocationObservedPrepared, AllocationObservedDraining, AllocationObservedFenced:
		return true
	default:
		return false
	}
}

func validPhaseTransition(from, to AllocationAuthoritativePhase) bool {
	if from == to {
		return true
	}
	switch to {
	case AllocationActive:
		return from == AllocationPreparing
	case AllocationFinalizing:
		return from == AllocationPreparing || from == AllocationActive
	case AllocationAborting:
		return from == AllocationPreparing || from == AllocationActive
	case AllocationReleasing:
		return from != AllocationReleasing
	default:
		return false
	}
}

func validSafeReason(reason SafeReason) bool {
	if reason.Code == "" || len(reason.Code) > 128 {
		return false
	}
	for index := range len(reason.Code) {
		value := reason.Code[index]
		letterOrDigit := value >= 'a' && value <= 'z' || value >= '0' && value <= '9'
		if index == 0 && !letterOrDigit || index != 0 && !letterOrDigit && value != '_' && value != '-' && value != '.' {
			return false
		}
	}
	return true
}

// summarizeAllocationReport is the Stage summary of this one allocation, so
// operations totals add counters by the same saturating rule (OBS-R112).
func summarizeAllocationReport(report reporting.AllocationFinalReport) MetricsSummary {
	return MetricsSummary(telemetry.Summarize(telemetry.BuildStageMetrics(
		nil, map[string]reporting.AllocationFinalReport{report.AllocationID: report},
	)))
}

func validMetricsSummary(summary MetricsSummary) bool {
	return telemetry.Summary(summary).Validate() == nil
}

func validExhaustedDimension(value string) bool {
	switch value {
	case "model_calls", "tool_calls", "total_tokens", "worker_calls", "wall_time":
		return true
	default:
		return false
	}
}

func cloneSafeReason(source *SafeReason) *SafeReason {
	if source == nil {
		return nil
	}
	result := *source
	return &result
}

func cloneAllocationExecutionConfig(source AllocationExecutionConfig) AllocationExecutionConfig {
	result := source
	if source.Credential != nil {
		credential := *source.Credential
		result.Credential = &credential
	}
	return result
}

func equalOptionalString(left, right *string) bool {
	return left == nil && right == nil || left != nil && right != nil && *left == *right
}
