package credentials

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestMCPPostgresCanonicalTokenSurvivesReopenedReaderAndReplay(t *testing.T) {
	f := newMCPStoreFixture(t)
	request := f.create(t, "canonical-token")
	changed, err := NewMCPGatewayKeyCredential(mcpFixtureEndpoint, "different-restricted-fixture-key")
	if err != nil {
		t.Fatal(err)
	}
	defer changed.Destroy()
	altered := request
	altered.Material = changed
	if _, err := f.service.Create(f.ctx, altered); !errors.Is(err, contracts.ErrIdempotencyConflict) {
		t.Fatal("changed token replay did not conflict")
	}
	reopened, err := pgxpool.NewWithConfig(f.ctx, f.pool.Config().Copy())
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	reader, err := NewRuntimeCredentialService(RuntimeCredentialServiceOptions{
		Pool: reopened, Lease: f.service.lease, Cipher: f.service.cipher,
		Usage: NewRuntimeCredentialRepository(reopened), Projects: f.service.projects,
		Audits: f.service.audits, Barrier: NewLifecycleBarrier(),
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, service := range []*RuntimeCredentialService{f.service, reader} {
		err := service.UsePlaintext(f.ctx, "canonical-token", []runtimesettings.RuntimeCredentialKind{runtimesettings.RuntimeCredentialMCPGatewayKey}, func(kind runtimesettings.RuntimeCredentialKind, raw []byte) error {
			var decoded mcpGatewayKeyMaterial
			if err := json.Unmarshal(raw, &decoded); err != nil {
				return err
			}
			if kind != runtimesettings.RuntimeCredentialMCPGatewayKey || decoded.Endpoint != mcpFixtureEndpoint || decoded.Token.Reveal() != "sk-fixture-mcp-canonical-token" {
				t.Fatal("stored MCP material changed the accepted endpoint or token")
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}
