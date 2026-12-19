package postgres

import (
	"bytes"
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

func TestMCPGatewayCredentialMigrationPreservesRowsAndCurrentLedger(t *testing.T) {
	url := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if url == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	defer cancel()
	pool, _ := isolatedPools(t, ctx, url)
	available, err := loadMigrations()
	if err != nil {
		t.Fatal(err)
	}
	if len(available) < 2 || available[1].name != "000002_mcp_gateway_credentials.sql" {
		t.Fatal("MCP migration must follow the current immutable baseline")
	}
	if _, err := applyMigrations(ctx, pool, MigrationBudgets{}, available[:1]); err != nil {
		t.Fatal(err)
	}
	insert := func(id, kind string) error {
		_, err := pool.Exec(ctx, `INSERT INTO runtime_credentials(credential_id,credential_kind,encryption_schema_version,key_id,nonce,ciphertext,created_by,created_at)
VALUES($1,$2,'contractor.runtime-credentials/v1',$3,$4,$5,'operator',clock_timestamp())`, id, kind, "sha256:"+strings.Repeat("a", 64), bytes.Repeat([]byte{1}, 12), bytes.Repeat([]byte{2}, 17))
		return err
	}
	if err := insert("existing", "http-proxy-bearer@1"); err != nil {
		t.Fatal(err)
	}
	if err := insert("before-mcp", "mcp-gateway-key@1"); SQLState(err) != SQLStateCheckViolation {
		t.Fatalf("baseline unexpectedly admitted MCP: %v", err)
	}
	if _, err := ApplyMigrations(ctx, pool, MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	if err := VerifyMigrations(ctx, pool); err != nil {
		t.Fatal(err)
	}
	if err := insert("after-mcp", "mcp-gateway-key@1"); err != nil {
		t.Fatal(err)
	}
	if err := insert("unknown", "mcp-gateway-key@2"); SQLState(err) != SQLStateCheckViolation {
		t.Fatalf("unknown kind admitted: %v", err)
	}
	var ciphertext []byte
	var kind string
	if err := pool.QueryRow(ctx, `SELECT credential_kind,ciphertext FROM runtime_credentials WHERE credential_id='existing'`).Scan(&kind, &ciphertext); err != nil {
		t.Fatal(err)
	}
	if kind != "http-proxy-bearer@1" || !bytes.Equal(ciphertext, bytes.Repeat([]byte{2}, 17)) {
		t.Fatal("migration changed an existing credential")
	}
	if _, err := ApplyMigrations(ctx, pool, MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	if err := VerifyMigrations(ctx, pool); err != nil {
		t.Fatal(err)
	}
}
