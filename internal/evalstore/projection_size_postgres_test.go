package evalstore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/evaldomain"
)

func TestSharedPostgresEvalObservedDocumentBound(t *testing.T) {
	pool := testPool(t)
	ctx := context.Background()
	scope := setupProject(t, pool, "owner", "eval")
	e := createExperiment(t, pool, scope, "experiment", "trace-1", "external-workflow")
	m := members(t, pool, e)[0]
	if _, err := admit(t, pool, e, m.MemberID, nil, "submit-first"); err != nil {
		t.Fatal(err)
	}
	claim := oneClaim(t, pool)
	reader := NewPostgresStore(pool, artifactpgtest.NewStorage())
	revision, err := reader.ProjectionRevision(ctx, e.OwnerID, e.ID, m.MemberID)
	if err != nil {
		t.Fatal(err)
	}
	view := evaldomain.MemberView{
		Member: evaldomain.MemberIdentity{
			ID: m.MemberID, SuiteID: m.SuiteID, CaseID: m.CaseID,
			Sample: m.Sample, VariantID: m.VariantID, CaseSHA256: m.CaseSHA256,
			BindingSHA256: m.BindingSHA256, Eligibility: m.Eligibility,
		},
		Execution:  &evaldomain.ExecutionView{State: "not_submitted"},
		Assessment: "unscored",
	}
	project := func(observation json.RawMessage) error {
		return transaction(pool, func(st *Store) error {
			return st.ProjectMember(ctx, scope, e.ID, m.MemberID, claim, revision, view, false, observation)
		})
	}
	load := func() []byte {
		t.Helper()
		var stored []byte
		if err := pool.QueryRow(ctx, `
SELECT observed_document FROM eval_member_projections
WHERE experiment_id = $1 AND member_id = $2`, e.ID, m.MemberID).Scan(&stored); err != nil {
			t.Fatal(err)
		}
		return stored
	}

	if err := project(nil); err != nil {
		t.Fatalf("absent observation: %v", err)
	}
	if load() != nil {
		t.Fatal("absent observation did not remain SQL NULL")
	}
	// Include a multibyte character: the bound counts bytes, not runes.
	observation := func(size int) json.RawMessage {
		const prefix, suffix = `{"label":"é`, `"}`
		return json.RawMessage(prefix + strings.Repeat("x", size-len(prefix)-len(suffix)) + suffix)
	}
	limit := observation(evaldomain.MaxDocumentBytes)
	if err := project(limit); err != nil {
		t.Fatalf("observation at byte limit: %v", err)
	}
	for _, attempt := range []struct {
		observation json.RawMessage
		code        string
	}{
		{observation(evaldomain.MaxDocumentBytes + 1), "eval_limit_exceeded"},
		{json.RawMessage("1"), "eval_invalid"},
		{json.RawMessage{}, "eval_invalid"},
	} {
		var domain *evaldomain.Error
		if err := project(attempt.observation); !errors.As(err, &domain) || domain.Code != attempt.code {
			t.Fatalf("observation of %d bytes: got %v, want %s before the database CHECK", len(attempt.observation), err, attempt.code)
		}
	}
	stored := load()
	if !bytes.Equal(stored, limit) {
		t.Fatalf("expected the original %d bytes, found %d", len(limit), len(stored))
	}
}
