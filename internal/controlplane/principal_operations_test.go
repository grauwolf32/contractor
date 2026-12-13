package controlplane

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
)

func TestPrincipalOperationsAppliesCommittedLabelsBeforeFollowupRead(t *testing.T) {
	for _, scenario := range []string{"read-failure", "cancelled-context"} {
		t.Run(scenario, func(t *testing.T) {
			clock := newTestClock()
			registry := newTestRegistry(t, clock)
			principal := agentprincipal.Principal{
				RuntimeAgentID: strings.Repeat("f", 64), Labels: []string{"old"}, LabelRevision: 1,
				CreatedBy: "runtime-registration", CreatedAt: clock.Now(),
				UpdatedBy: "runtime-registration", UpdatedAt: clock.Now(),
			}
			registration := testRegistration("agent-followup-read")
			if _, err := registry.RegisterAuthenticated(AuthenticatedPrincipal{
				RuntimeAgentID: principal.RuntimeAgentID, Labels: principal.Labels, LabelRevision: 1,
			}, registration); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			catalog := &principalOperationsCatalogFake{principal: principal}
			catalog.afterReplace = func() {
				if scenario == "cancelled-context" {
					cancel()
				} else {
					catalog.getErr = errors.New("follow-up read failed")
				}
			}
			operations, err := NewPrincipalOperations(catalog, registry)
			if err != nil {
				t.Fatal(err)
			}
			if _, _, err := operations.ReplaceLabels(ctx, principal.RuntimeAgentID, 1,
				[]string{"new"}, "replace-key", "operator", clock.Now()); err == nil {
				t.Fatal("fixture follow-up read unexpectedly succeeded")
			}
			snapshot, err := registry.GetAgent(registration.InstanceID)
			if err != nil || snapshot.Principal.LabelRevision != 2 ||
				!equalTestStrings(snapshot.Principal.Labels, []string{"new"}) {
				t.Fatalf("committed labels did not reach Registry: %+v, %v", snapshot, err)
			}
		})
	}
}

func TestPrincipalOperationsSeparatesOfflineBusyAndAdapterMismatch(t *testing.T) {
	clock := newTestClock()
	registry := newTestRegistry(t, clock)
	principal := agentprincipal.Principal{
		RuntimeAgentID: strings.Repeat("e", 64), Labels: []string{"debug"}, LabelRevision: 1,
		CreatedBy: "runtime-registration", CreatedAt: clock.Now(),
		UpdatedBy: "runtime-registration", UpdatedAt: clock.Now(),
	}
	registration := testRegistration("agent-principal-operations")
	registration.SupportedRuntimeAdapters = []runtimesettings.RuntimeAdapterRef{}
	if _, err := registry.RegisterAuthenticated(AuthenticatedPrincipal{
		RuntimeAgentID: principal.RuntimeAgentID,
		Labels:         principal.Labels, LabelRevision: principal.LabelRevision,
	}, registration); err != nil {
		t.Fatal(err)
	}
	if _, err := registry.HeartbeatAuthenticated(
		principal.RuntimeAgentID, heartbeat(registration.InstanceID, 1, 0),
	); err != nil {
		t.Fatal(err)
	}
	if _, err := registry.HeartbeatAuthenticated(
		principal.RuntimeAgentID, heartbeat(registration.InstanceID, 2, 1),
	); err != nil {
		t.Fatal(err)
	}
	catalog := &principalOperationsCatalogFake{
		principal: principal, required: []string{"otlp-http@1"},
	}
	operations, err := NewPrincipalOperations(catalog, registry)
	if err != nil {
		t.Fatal(err)
	}
	projection, err := operations.Get(t.Context(), principal.RuntimeAgentID)
	if err != nil || projection.Availability != PrincipalAdapterCapabilityMismatch ||
		len(projection.MissingRuntimeAdapters) != 1 || projection.Live == nil ||
		projection.Live.InstanceID != registration.InstanceID {
		t.Fatalf("capability mismatch projection = (%+v, %v)", projection, err)
	}

	catalog.required = []string{}
	updated, replayed, err := operations.ReplaceLabels(
		t.Context(), principal.RuntimeAgentID, 1, []string{}, "replace-key", "operator", clock.Now(),
	)
	if err != nil || replayed || updated.Availability != PrincipalAvailable || updated.Principal.LabelRevision != 2 {
		t.Fatalf("updated projection = (%+v, %v, %v)", updated, replayed, err)
	}
	candidates := registry.PlacementCandidates()
	if len(candidates) != 1 || candidates[0].Principal.LabelRevision != 2 || len(candidates[0].Principal.Labels) != 0 {
		t.Fatalf("placement principal was not synchronized: %+v", candidates)
	}

	clock.Advance(61 * time.Second)
	registry.PollAllocationLosses()
	offline, err := operations.Get(t.Context(), principal.RuntimeAgentID)
	if err != nil || offline.Availability != PrincipalOffline || offline.Live != nil {
		t.Fatalf("offline projection = (%+v, %v)", offline, err)
	}
}

func TestPrincipalOperationsListUsesBatchedAdapterFacts(t *testing.T) {
	principal := agentprincipal.Principal{
		RuntimeAgentID: strings.Repeat("a", 64), Labels: []string{"debug"}, LabelRevision: 1,
	}
	catalog := &principalOperationsCatalogFake{
		principal: principal, required: []string{"otlp-http@1"}, hasMore: true,
	}
	operations, err := NewPrincipalOperations(catalog, newTestRegistry(t, newTestClock()))
	if err != nil {
		t.Fatal(err)
	}
	page, hasMore, err := operations.List(t.Context(), "", 1)
	if err != nil || !hasMore || len(page) != 1 ||
		!equalTestStrings(page[0].RequiredRuntimeAdapters, []string{"otlp-http@1"}) ||
		page[0].Availability != PrincipalOffline || catalog.batchCalls != 1 || catalog.adapterCalls != 0 {
		t.Fatalf("batched list = (%+v, %v, %v), calls=%d/%d", page, hasMore, err, catalog.batchCalls, catalog.adapterCalls)
	}
}

type principalOperationsCatalogFake struct {
	principal    agentprincipal.Principal
	required     []string
	hasMore      bool
	batchCalls   int
	adapterCalls int
	getErr       error
	afterReplace func()
}

func (f *principalOperationsCatalogFake) Get(
	ctx context.Context, _ string,
) (agentprincipal.Principal, error) {
	if err := ctx.Err(); err != nil {
		return agentprincipal.Principal{}, err
	}
	if f.getErr != nil {
		return agentprincipal.Principal{}, f.getErr
	}
	return f.principal, nil
}

func (f *principalOperationsCatalogFake) ListWithRequiredRuntimeAdapters(
	context.Context, string, int,
) ([]agentprincipal.AdapterRow, bool, error) {
	f.batchCalls++
	return []agentprincipal.AdapterRow{{
		Principal: f.principal, RequiredRuntimeAdapters: append([]string{}, f.required...),
	}}, f.hasMore, nil
}

func (f *principalOperationsCatalogFake) RequiredRuntimeAdapters(
	context.Context, []string,
) ([]string, error) {
	f.adapterCalls++
	return append([]string{}, f.required...), nil
}

func (f *principalOperationsCatalogFake) ReplaceLabelsIdempotent(
	_ context.Context, _ string, expected uint64, labels []string, _ string, actor string, at time.Time,
) (agentprincipal.MutationResult, error) {
	if f.principal.LabelRevision != expected {
		return agentprincipal.MutationResult{}, runtimeconfig.ErrPrecondition
	}
	f.principal.Labels = append([]string{}, labels...)
	f.principal.LabelRevision++
	f.principal.UpdatedBy = actor
	f.principal.UpdatedAt = at
	result := f.principal
	if f.afterReplace != nil {
		f.afterReplace()
	}
	return agentprincipal.MutationResult{Principal: &result}, nil
}

func (f *principalOperationsCatalogFake) DeleteIdempotent(
	context.Context, string, uint64, string, string, time.Time,
) (agentprincipal.MutationResult, error) {
	return agentprincipal.MutationResult{Deleted: true}, nil
}

func TestOfflinePrincipalProjectionRejectsLiveFacts(t *testing.T) {
	t.Parallel()
	projection := RuntimeAgentPrincipalProjection{
		Availability: PrincipalOffline,
		Live:         &RuntimeAgentObservation{InstanceID: "agent-1"},
	}
	if err := projection.Validate(); err == nil || err.Error() != "offline Runtime Agent principal contains live facts" {
		t.Fatalf("offline projection with live facts = %v", err)
	}
}

func TestPrincipalPageObservesOneRegistryInstant(t *testing.T) {
	r := newTestRegistry(t, newTestClock())
	ids := make([]string, 128)
	for i := range ids {
		ids[i] = fmt.Sprintf("%064x", i+1)
		id := fmt.Sprintf("agent-%d", i)
		r.agents[id] = &agentEntry{principal: AuthenticatedPrincipal{RuntimeAgentID: ids[i]}, registration: testRegistration(id), principalClaimDeadline: time.Minute}
	}
	reads := 0
	r.monotonicNow = func() time.Duration { reads++; return time.Second }
	observations := r.PrincipalRuntimeObservations(ids)
	if reads != 1 || len(observations) != len(ids) {
		t.Fatalf("clock reads %d observations %d", reads, len(observations))
	}
	for i, id := range ids {
		if observations[id] == nil || observations[id].InstanceID != fmt.Sprintf("agent-%d", i) {
			t.Fatalf("wrong observation %d", i)
		}
	}
}

func TestPrincipalAvailabilityFollowsConfirmedIncarnation(t *testing.T) {
	clock := newTestClock()
	r := newTestRegistry(t, clock)
	p := testPrincipal("e")
	a := testRegistration("initial-runtime")
	catalog := &principalOperationsCatalogFake{principal: agentprincipal.Principal{
		RuntimeAgentID: p.RuntimeAgentID, Labels: []string{}, LabelRevision: 1,
		CreatedAt: clock.Now(), UpdatedAt: clock.Now(), CreatedBy: "runtime-registration", UpdatedBy: "runtime-registration",
	}}
	service, err := NewPrincipalOperations(catalog, r)
	if err != nil {
		t.Fatal(err)
	}
	check := func(id string, want RuntimeAgentPrincipalAvailability) {
		t.Helper()
		view, err := service.Get(t.Context(), p.RuntimeAgentID)
		if err != nil || view.Live == nil || view.Live.InstanceID != id || view.Availability != want ||
			(view.Live.AvailableSlots > 0) != (want == PrincipalAvailable) {
			t.Fatalf("expected %s %s: %+v %v", id, want, view, err)
		}
	}
	if _, err := r.RegisterAuthenticated(p, a); err != nil {
		t.Fatal(err)
	}
	check(a.InstanceID, PrincipalSlotUnavailable)
	send := func(seq uint64) {
		t.Helper()
		if _, err := r.HeartbeatAuthenticated(p.RuntimeAgentID, heartbeat(a.InstanceID, seq, seq-1)); err != nil {
			t.Fatal(err)
		}
	}
	send(1)
	check(a.InstanceID, PrincipalSlotUnavailable)
	send(2)
	check(a.InstanceID, PrincipalAvailable)
	if _, err = r.ReserveAll(slotRequest(t, "stage-old", 1)); err != nil {
		t.Fatal(err)
	}
	clock.Advance(61 * time.Second)
	b := testRegistration("next-runtime")
	registerReadyAs(t, r, p, b)
	clock.Advance(time.Second)
	send(3)
	check(b.InstanceID, PrincipalAvailable)
}
