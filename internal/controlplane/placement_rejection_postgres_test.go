package controlplane

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configload/configloadtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// A configured model alias alone does not grant use of a new exact policy.
// Reproduce the compactor32k incident through the real RuntimeConfig resolver
// and PostgreSQL placement path, including the main and summarizer siblings.
func TestPlacementPostgresRejectsUnauthorizedWorkerConfiguration(t *testing.T) {
	for _, consumer := range []string{"main", "compactor", "summarizer"} {
		t.Run(consumer, func(t *testing.T) {
			ctx := t.Context()
			pool := isolatedPlacementPool(t, ctx)
			f := newPlacementFixture(t, ctx, pool, nil)
			f.selection.ModelPolicy.ContextWindowTokens = 8192
			f.selection.ModelPolicy.MaxOutputTokens = 512
			f.registerCandidate(t, ctx, "rejected-runtime", "1", nil)
			metadata := resolved.CredentialMetadata{
				Ref: *f.selection.Credential, LLMGateway: f.selection.LLMGateway.Ref,
				ModelPolicies: []contracts.ModelPolicyRef{f.selection.ModelPolicy.Ref},
				Models:        []string{f.selection.ModelPolicy.Model},
			}
			if consumer == "main" {
				metadata.ModelPolicies[0].PolicyID = "other-authorized-policy"
			} else {
				policy := contracts.ResolvedModelPolicy{
					Ref:   contracts.ModelPolicyRef{PolicyID: consumer + "-policy", Version: "1", Digest: "sha256:" + strings.Repeat("d", 64)},
					Model: consumer + "-model", ContextWindowTokens: 4096, MaxOutputTokens: 512,
					MaxModelCalls: 1, MaxTotalTokens: 8192,
				}
				metadata.Models = append(metadata.Models, policy.Model)
				if consumer == "compactor" {
					if err := policy.ValidateForCompactor(); err != nil {
						t.Fatal(err)
					}
					f.selection.CompactorModelPolicy = &policy
					f.selection.Origins.CompactorModelPolicy = "workflow.executionConfig.workers"
				} else {
					if err := policy.ValidateForWorkerSummarizer(); err != nil {
						t.Fatal(err)
					}
					f.selection.SummarizerModelPolicy = &policy
					f.selection.Origins.SummarizerModelPolicy = "workflow.executionConfig.workers"
				}
			}
			provider, err := credentials.NewStaticProvider([]credentials.StaticEntry{{Metadata: metadata, Token: contracts.NewSecretString("placement-rejection-test")}})
			if err != nil {
				t.Fatal(err)
			}
			f.allocator.llmCredentials = provider
			request := f.request()
			if consumer == "compactor" {
				request.Bindings[0].ContextManagement = contracts.WorkerContextManagement{Strategy: contracts.ContextStrategyCompact,
					WorkerCompaction: &contracts.WorkerCompaction{
						Instructions:       contracts.ResolvedInstructions{Ref: "instructions/test-compaction.md", Digest: "sha256:" + strings.Repeat("b", 64), Text: "Summarize the observed evidence."},
						ContextWindowRatio: 0.75, KeepRecentGroups: 1, MaxCompactions: 4,
					}}
			} else if consumer == "summarizer" {
				request.Bindings[0].AgentTemplate.Summarizer = &contracts.WorkerSummarizerConfig{ContextWindowRatio: 0.9}
				request.Bindings[0].ContextManagement = contracts.WorkerContextManagement{Strategy: contracts.ContextStrategyTerminal}
			}
			if got, err := f.allocator.ReserveAllContext(ctx, request); !errors.Is(err, ErrConfigurationRejected) || len(got) != 0 {
				t.Fatalf("unauthorized %s placement = %d reservations, %v", consumer, len(got), err)
			}
			rows, err := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage()).ListStageAllocations(ctx, f.stageExecutionID)
			if err != nil || len(rows) != 0 || len(f.registry.PlacementCandidates()) != 1 {
				t.Fatalf("rejection retained capacity or allocation rows: rows=%d err=%v", len(rows), err)
			}
		})
	}
}

func TestPlacementPostgresConfigurationRejectionPreservesAlternatives(t *testing.T) {
	for _, busy := range []bool{false, true} {
		t.Run(map[bool]string{false: "idle authorized alternative", true: "busy authorized alternative"}[busy], func(t *testing.T) {
			ctx := t.Context()
			pool := isolatedPlacementPool(t, ctx)
			f := newPlacementFixture(t, ctx, pool, nil)
			f.registerCandidateWithLabels(t, ctx, "rejected", "1", nil, []string{"missing-binding"})
			good := f.registerCandidate(t, ctx, "authorized", "2", nil)
			if busy {
				f.occupy(t, "authorized", good)
				if _, err := f.allocator.ReserveAllContext(ctx, f.request()); !errors.Is(err, ErrInsufficientCapacity) {
					t.Fatalf("busy valid alternative = %v, want ordinary capacity wait", err)
				}
				if err := f.registry.DiscardCandidateReservations("stage-occupying-authorized"); err != nil {
					t.Fatal(err)
				}
			}
			got, err := f.allocator.ReserveAllContext(ctx, f.request())
			if err != nil || len(got) != 1 || got[0].Grant.RuntimeAgentID != good {
				t.Fatalf("authorized alternative = %d reservations, %v", len(got), err)
			}
		})
	}
}

func TestPlacementPostgresRejectsConfigurationForOneOfMultipleBindings(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPlacementPool(t, ctx)
	f := newPlacementFixture(t, ctx, pool, nil)
	f.registerCandidate(t, ctx, "runtime-one", "1", nil)
	f.registerCandidate(t, ctx, "runtime-two", "2", nil)
	request := f.request()
	other := request.Bindings[0]
	other.LogicalAgentName, other.Namespace = "other", "other"
	selection := f.selection
	selection.ModelPolicy.Ref.PolicyID = "other-worker-policy"
	provider, err := credentials.NewStaticProvider([]credentials.StaticEntry{{Metadata: resolved.CredentialMetadata{
		Ref: *f.selection.Credential, LLMGateway: f.selection.LLMGateway.Ref,
		ModelPolicies: []contracts.ModelPolicyRef{f.selection.ModelPolicy.Ref}, Models: []string{f.selection.ModelPolicy.Model},
	}, Token: contracts.NewSecretString("multi-binding-rejection-test")}})
	if err != nil {
		t.Fatal(err)
	}
	f.allocator.llmCredentials = provider
	// This binding selects an unauthorized exact policy, while builder's
	// selection is authorized. Both Runtime selections are otherwise valid.
	other.RuntimeSelection = &selection
	request.Bindings = append(request.Bindings, other)
	if _, err := f.allocator.ReserveAllContext(ctx, request); !errors.Is(err, ErrConfigurationRejected) {
		t.Fatalf("one rejected binding = %v", err)
	}
}

func TestPlacementPostgresRefreshesRejectedBusyAlternative(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPlacementPool(t, ctx)
	f := newPlacementFixture(t, ctx, pool, nil)
	f.registerCandidateWithLabels(t, ctx, "rejected-idle", "1", nil, []string{"missing-binding"})
	busy := f.registerCandidateWithLabels(t, ctx, "stale-busy", "2", nil, []string{"missing-binding"})
	f.occupy(t, "stale-busy", busy)
	if _, err := agentprincipal.NewRepository(pool).ReplaceLabels(ctx, busy, 1, []string{}, "operator", time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if _, err := f.allocator.ReserveAllContext(ctx, f.request()); !errors.Is(err, ErrInsufficientCapacity) {
			t.Fatalf("corrected but busy alternative = %v, want capacity deferral", err)
		}
	}
	if err := f.registry.DiscardCandidateReservations("stage-occupying-stale-busy"); err != nil {
		t.Fatal(err)
	}
	got, err := f.allocator.ReserveAllContext(ctx, f.request())
	if err != nil || len(got) != 1 || got[0].Grant.RuntimeAgentID != busy {
		t.Fatalf("corrected alternative after release = %d reservations, %v", len(got), err)
	}
}

func TestPlacementPostgresToolConfigurationRejection(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPlacementPool(t, ctx)
	f := newPlacementFixture(t, ctx, pool, nil)
	catalog, _, err := configload.LoadUnionReadOnly("../../testdata/configs-scan", filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	f.template, err = configloadtest.AgentTemplate(catalog, "nuclei-scan@1")
	if err != nil {
		t.Fatal(err)
	}
	f.registerCandidateWithLabels(t, ctx, "rejected-tool", "1", nil, []string{"missing-binding"})
	request := ReservationRequest{RunID: f.runID, StageExecutionID: f.stageExecutionID, RuntimeConfig: &f.runtimeSnapshot, ModelFree: true,
		Bindings: []BindingRequirement{{LogicalAgentName: "scanner", Namespace: "scanner", AgentTemplate: f.template,
			WorkerSessionMode: contracts.WorkerSessionIsolated, ContextManagement: contracts.WorkerContextManagement{Strategy: contracts.ContextStrategyNone}, RuntimeSelection: &resolved.ResolvedConsumerExecutionConfig{}}},
	}
	if _, err := f.allocator.ReserveAllContext(ctx, request); !errors.Is(err, ErrConfigurationRejected) {
		t.Fatalf("model-free configuration rejection = %v", err)
	}
}

// Opaque failures must retain their identity even when discovered only while
// resolving a busy alternative after an otherwise rejected idle candidate.
func TestPlacementPostgresBusyAlternativePreservesInfrastructureFailure(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPlacementPool(t, ctx)
	f := newPlacementFixture(t, ctx, pool, nil)
	f.registerCandidateWithLabels(t, ctx, "rejected", "1", nil, []string{"missing-binding"})
	f.occupy(t, "busy", f.registerCandidate(t, ctx, "busy", "2", nil))
	opaque := errors.New("private credential backend failure")
	f.allocator.llmCredentials = &placementCountingLLMLookup{base: f.allocator.llmCredentials, err: opaque}
	if _, err := f.allocator.ReserveAllContext(context.WithoutCancel(ctx), f.request()); !errors.Is(err, opaque) {
		t.Fatalf("busy alternative lookup = %v, want original infrastructure error", err)
	}
}
