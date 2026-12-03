package postgres

import (
	"slices"
	"testing"

	"github.com/jackc/pgx/v5"
)

func TestConfigurationKeysMigrationExtendsExistingReceiptsOnly(t *testing.T) {
	ctx := t.Context()
	pool, _ := isolatedPools(t, ctx, storageReviewDatabaseURL(t))
	migrations, err := loadMigrations()
	if err != nil {
		t.Fatal(err)
	}
	if len(migrations) < 6 || migrations[5].version != 6 {
		t.Fatal("configuration receipt migration missing")
	}
	if _, err := applyMigrations(ctx, pool, MigrationBudgets{}, migrations[:5]); err != nil {
		t.Fatal(err)
	}
	relations := func() []string {
		t.Helper()
		var result []string
		if err := pool.QueryRow(ctx, `SELECT array_agg(relname ORDER BY relname) FROM pg_class WHERE relnamespace = current_schema()::regnamespace AND relkind IN ('r','p','v','m')`).Scan(&result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	before := relations()
	oldKey := RuntimeManagementReceiptKey(keyedDigest("a"))
	if err := claimReceipt(ctx, pool, oldKey, Receipt{Operation: "runtime-label.create", ResourceID: "label", RequestDigest: keyedDigest("b"), Response: []byte(`{}`)}); err != nil {
		t.Fatal(err)
	}
	if _, err := applyMigrations(ctx, pool, MigrationBudgets{}, migrations); err != nil {
		t.Fatal(err)
	}
	if after := relations(); !slices.Equal(before, after) {
		t.Fatalf("migration changed relations: before=%v after=%v", before, after)
	}
	if receipt, found, err := FindReceipt(ctx, pool, oldKey, keyedDigest("b")); err != nil || !found || receipt.ResourceID != "label" {
		t.Fatalf("prior receipt changed: %+v %v", receipt, err)
	}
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
