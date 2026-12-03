package config

import (
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
)

// The key is checked on a fresh Manager before any replay of the original
// request. Replaying first would hide a process-local implementation.
func TestPublicationKeysPostgresRestartAndLostDurableLinkReply(t *testing.T) {
	pool := modelAuditPool(t)
	for _, kind := range []ConfigurationKind{ConfigurationModelPolicies, ConfigurationLLMGateways, configurationWorkflows} {
		for _, lostReply := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/lost-reply-%t", kind, lostReply), func(t *testing.T) {
				root, managed := copyCoreFixture(t), filepath.Join(t.TempDir(), "managed")
				request := validPolicyPublication(t.Name())
				request.IdempotencyKey = strings.ReplaceAll(t.Name(), "/", ":")
				if kind == configurationWorkflows {
					request = workflowPublication(t, "published-copy")
					request.IdempotencyKey = strings.ReplaceAll(t.Name(), "/", ":")
				} else if kind == ConfigurationLLMGateways {
					request = PublicationRequest{Kind: kind, Name: "published-gateway", Version: "1", IdempotencyKey: request.IdempotencyKey,
						LLMGateway: &LLMGatewayPublication{Protocol: llmgateway.OpenAICompatibleProtocol, URL: "https://example.test/v1"}}
				}
				manager := newTestManager(t, root, managed, ManagerOptions{PublicationKeys: NewPublicationKeys(pool), AfterDurablePublish: func(ConfigurationResource) error {
					if lostReply {
						return io.ErrUnexpectedEOF
					}
					return nil
				}})
				_, err := manager.Publish(t.Context(), request)
				if (lostReply && !errors.Is(err, io.ErrUnexpectedEOF)) || (!lostReply && err != nil) {
					t.Fatalf("first publish: %v", err)
				}
				restarted := newTestManager(t, root, managed, ManagerOptions{PublicationKeys: NewPublicationKeys(pool)})
				changed := request
				if kind == configurationWorkflows {
					changed.ManifestYAML = strings.Replace(changed.ManifestYAML, "name: published-copy", "name: another-copy", 1)
				} else {
					changed.Name = "another-name"
				}
				if _, err := restarted.Publish(t.Context(), changed); !errors.Is(err, contracts.ErrIdempotencyConflict) {
					t.Fatalf("changed identity after restart: %v", err)
				}
				changed = request
				switch kind {
				case configurationWorkflows:
					changed.ManifestYAML = strings.Replace(changed.ManifestYAML, "Copy the source artifact", "Change the source artifact", 1)
				case ConfigurationModelPolicies:
					changed.ModelPolicy = &ModelPolicyPublication{Model: "another-model"}
				case ConfigurationLLMGateways:
					changed.LLMGateway = &LLMGatewayPublication{Protocol: llmgateway.OpenAICompatibleProtocol, URL: "https://other.test/v1"}
				}
				if _, err := restarted.Publish(t.Context(), changed); !errors.Is(err, contracts.ErrIdempotencyConflict) {
					t.Fatalf("changed body after restart: %v", err)
				}
				crossKind := workflowPublication(t, "cross-kind")
				if kind == configurationWorkflows {
					crossKind = validPolicyPublication(request.IdempotencyKey)
				}
				crossKind.IdempotencyKey = request.IdempotencyKey
				if _, err := restarted.Publish(t.Context(), crossKind); !errors.Is(err, contracts.ErrIdempotencyConflict) {
					t.Fatalf("changed kind after restart: %v", err)
				}
				if result, err := restarted.Publish(t.Context(), request); err != nil || !result.Replayed {
					t.Fatalf("original replay: %+v %v", result, err)
				}
				// Fresh keys on the same identity are retained too, without a Manager map.
				request.IdempotencyKey += ":alias"
				if result, err := restarted.Publish(t.Context(), request); err != nil || !result.Replayed {
					t.Fatalf("alias replay: %+v %v", result, err)
				}
				crossKind.IdempotencyKey = request.IdempotencyKey
				again := newTestManager(t, root, managed, ManagerOptions{PublicationKeys: NewPublicationKeys(pool)})
				if _, err := again.Publish(t.Context(), crossKind); !errors.Is(err, contracts.ErrIdempotencyConflict) {
					t.Fatalf("alias after restart: %v", err)
				}
			})
		}
	}
}

type faultPublicationKeys struct {
	PublicationKeys
	bind func(context.Context, string, string) error
}

func (s faultPublicationKeys) Bind(ctx context.Context, key, digest string) error {
	return s.bind(ctx, key, digest)
}

func TestPublicationKeysPostgresReceiptFailuresPrecedeFilesystem(t *testing.T) {
	pool := modelAuditPool(t)
	for _, edge := range []string{"rejected", "commit-reply-lost", "cancel-after-commit"} {
		t.Run(edge, func(t *testing.T) {
			root, managed := copyCoreFixture(t), filepath.Join(t.TempDir(), "managed")
			keys := NewPublicationKeys(pool)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			manager := newTestManager(t, root, managed, ManagerOptions{PublicationKeys: faultPublicationKeys{PublicationKeys: keys, bind: func(ctx context.Context, key, digest string) error {
				if edge == "rejected" {
					return io.ErrUnexpectedEOF
				}
				if err := keys.Bind(ctx, key, digest); err != nil {
					return err
				}
				if edge == "cancel-after-commit" {
					cancel()
					return nil
				}
				return io.ErrUnexpectedEOF // COMMIT succeeded; acknowledgement did not arrive.
			}}})
			request := validPolicyPublication(edge)
			before := manager.Snapshot()
			_, err := manager.Publish(ctx, request)
			want := io.ErrUnexpectedEOF
			if edge == "cancel-after-commit" {
				want = context.Canceled
			}
			if !errors.Is(err, want) || manager.Snapshot() != before {
				t.Fatalf("failed publish: %v", err)
			}
			restarted := newTestManager(t, root, managed, ManagerOptions{PublicationKeys: NewPublicationKeys(pool)})
			if _, err := restarted.Configuration(ConfigurationModelPolicies, "ui-worker@2"); !errors.Is(err, ErrConfigurationNotFound) {
				t.Fatalf("receipt failure wrote YAML: %v", err)
			}
			changed := request
			changed.Name = "different-policy"
			_, err = restarted.Publish(t.Context(), changed)
			if edge == "rejected" {
				if err != nil {
					t.Fatalf("rolled back key stayed bound: %v", err)
				}
				return
			}
			if !errors.Is(err, contracts.ErrIdempotencyConflict) {
				t.Fatalf("reserved key lost: %v", err)
			}
			if result, err := restarted.Publish(t.Context(), request); err != nil || result.Replayed {
				t.Fatalf("finish reserved intent: %+v %v", result, err)
			}
		})
	}
}
