package postgres

import (
	"testing"

	"github.com/jackc/pgx/v5"
)

func TestPostgresConfigurationReceiptsEnforcePublicationShape(t *testing.T) {
	f := newKeyedFixture(t)
	ctx, pool := f.ctx, f.pool
	key := ConfigurationReceiptKey("publication")
	receipt := Receipt{Operation: "configuration.publish", ResourceID: "managed-catalog", Response: []byte(`{}`), RequestDigest: keyedDigest("c")}
	if err := InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		_, _, err := KeyedMutation(ctx, tx, key, receipt.RequestDigest, func() (Receipt, error) { return receipt, nil })
		return err
	}); err != nil {
		t.Fatal(err)
	}
	for _, invalid := range []string{"owner", "operation", "resource", "response", "digest", "key", "scope"} {
		t.Run(invalid, func(t *testing.T) {
			badKey, bad := ConfigurationReceiptKey("invalid-"+invalid), receipt
			switch invalid {
			case "owner":
				bad.OwnerID = "owner"
			case "operation":
				bad.Operation = "configuration.delete"
			case "resource":
				bad.ResourceID = "other"
			case "response":
				bad.Response = []byte(`{"success":true}`)
			case "digest":
				bad.RequestDigest = "invalid"
			case "key":
				badKey.key = "bad key"
			case "scope":
				badKey.scope = []string{"configuration", "other"}
			}
			if err := claimReceipt(ctx, pool, badKey, bad); Classify(err) != ClassInvalid {
				t.Fatalf("invalid receipt accepted: %v", err)
			}
		})
	}
	if _, err := pool.Exec(ctx, `DELETE FROM mutation_receipts WHERE key_scope=ARRAY['configuration']`); Classify(err) != ClassRejected {
		t.Fatalf("durable publication key removed: %v", err)
	}
}
