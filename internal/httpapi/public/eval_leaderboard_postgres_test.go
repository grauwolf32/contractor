package public

import (
	"fmt"
	"net/url"
	"testing"

	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalstore"
)

// Copy the tiny published matrix, including its projection keys, into an
// older series and more than a page of newer incompatible series. Installing
// all copies in one transaction also exercises tied creation timestamps.
func TestSharedEvalPostgresLeaderboardHistory(t *testing.T) {
	h, e, _ := completedEvalFixture(t)
	ctx := t.Context()
	tx, err := h.pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	for _, sql := range []string{
		`WITH base AS (SELECT *,convert_from(plan_setup,'UTF8')::jsonb AS setup
 FROM eval_experiments WHERE experiment_id=$1)
 INSERT INTO eval_experiments(experiment_id,owner_id,project_id,portable_id,control_mode,name,state,
 expected_count,max_in_flight,wall_ms,plan_kind,plan_document,plan_sha256,plan_setup,plan_readiness,plan_created_at,created_at)
 SELECT 'copy-'||i,owner_id,project_id,'copy-'||i,control_mode,'Copy '||i,'finished',expected_count,
 max_in_flight,wall_ms,plan_kind,plan_document,plan_sha256,
 convert_to((CASE
 WHEN i=1 THEN jsonb_set(setup,'{caseIds}',(SELECT jsonb_agg(c ORDER BY n DESC) FROM jsonb_array_elements(setup->'caseIds') WITH ORDINALITY t(c,n)))
 WHEN i=2 THEN jsonb_set(setup,'{variants,1,selector}','"new@4"')
 WHEN i<=11 THEN setup
 WHEN i=12 THEN jsonb_set(setup,'{dataset,revision}','"other"')
 WHEN i=13 THEN jsonb_set(setup,'{caseIds,0}','"different"')
 WHEN i=14 THEN jsonb_set(setup,'{comparison,gates,maxQualityDrop}','0.317')
 WHEN i=15 THEN jsonb_set(setup,'{repetitions}','30')
 WHEN i IN (16,17) THEN setup - 'dataset'
 ELSE jsonb_set(setup,'{budgets,wallMs}',to_jsonb(2000000+i)) END)::text,'UTF8'),
 plan_readiness,plan_created_at,created_at+CASE WHEN i<=11 THEN interval '1 minute' ELSE interval '1 hour' END
 FROM base CROSS JOIN generate_series(1,72)i`,
		`INSERT INTO eval_members(experiment_id,member_id,pair_id,ordinal,suite_id,case_id,sample,variant_id,
 case_sha256,binding_sha256,eligibility,execution_kind,recipe,submission_key)
 SELECT 'copy-'||i,member_id,pair_id,ordinal,suite_id,case_id,sample,variant_id,case_sha256,binding_sha256,
 eligibility,execution_kind,recipe,'copy-'||i||'-'||ordinal FROM eval_members CROSS JOIN generate_series(1,72)i WHERE experiment_id=$1`,
		`INSERT INTO eval_view_pairs SELECT 'copy-'||i,generation,ordinal,pair_id,suite_id,document,regression,unresolved,
 tokens_a,tokens_b,duration_a,duration_b,complete_a,complete_b,member_ordinal_a,member_ordinal_b,variant_a,variant_b,
 eligibility_a,eligibility_b,execution_state_a,execution_state_b,assessment_a,assessment_b,conflicting_a,conflicting_b
 FROM eval_view_pairs CROSS JOIN generate_series(1,72)i WHERE experiment_id=$1`,
		`UPDATE eval_projection_queue q SET published_revision=q.revision,snapshot_id='view-'||q.experiment_id,
 generation=orig.generation,pins_verified=orig.pins_verified,summary=orig.summary,suites=orig.suites,published_at=clock_timestamp()
 FROM eval_projection_queue orig WHERE orig.experiment_id=$1 AND q.experiment_id LIKE 'copy-%'`,
	} {
		if _, err := tx.Exec(ctx, sql, e.ID); err != nil {
			t.Fatal(err)
		}
	}
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	foreign := evalstore.LeaderboardParams{OwnerID: "user-2", Limit: 50}
	if result, err := h.service.Leaderboard(ctx, foreign); err != nil || len(result.Series) != 0 {
		t.Fatalf("unexpected foreign series %+v, %v", result, err)
	}
	foreign.ExperimentID = e.ID
	if _, err := h.service.Leaderboard(ctx, foreign); !evaldomain.IsCode(err, "eval_not_found") {
		t.Fatalf("foreign leaderboard %v", err)
	}
	const series = "/v1/eval-leaderboard/series?limit=50"
	base := "/v1/eval-experiments/" + e.ID + "/leaderboard?limit=5"
	type groups struct {
		Items []evalstore.LeaderboardSeries
		Page  evalPageInfo
	}
	type results struct {
		Items []evalstore.LeaderboardEntry
		Page  evalPageInfo
	}
	first := apiDecode[groups](t, h.request(t, "GET", series, nil, "", "", 200))
	if len(first.Items) != 50 || !first.Page.HasMore {
		t.Fatalf("first page %d", len(first.Items))
	}
	other := apiDecode[groups](t, h.request(t, "GET", series+"&cursor="+url.QueryEscape(*first.Page.NextCursor), nil, "", "", 200))
	if len(other.Items) != 12 || other.Page.HasMore || other.Items[11].ExperimentCount != 12 {
		t.Fatalf("series %+v", other)
	}
	group := other.Items[11]
	seen := map[string]bool{}
	cursor := ""
	for page := 0; page < 3; page++ {
		res := apiDecode[results](t, h.request(t, "GET", base+cursor, nil, "", "", 200))
		for _, row := range res.Items {
			if seen[row.ExperimentID] || row.Total.Count != 4 || row.SeriesID != group.SeriesID {
				t.Fatalf("entry %+v", row)
			}
			seen[row.ExperimentID] = true
		}
		if !res.Page.HasMore {
			break
		}
		cursor = "&cursor=" + url.QueryEscape(*res.Page.NextCursor)
	}
	if len(seen) != 12 || !seen[e.ID] {
		t.Fatalf("members %v", seen)
	}
	for i := 1; i <= 11; i++ {
		if !seen[fmt.Sprintf("copy-%d", i)] {
			t.Fatal(i)
		}
	}
	h.request(t, "GET", "/v1/eval-experiments/copy-1/leaderboard?limit=5"+cursor, nil, "", "", 422)
	if _, err = h.pool.Exec(ctx, `UPDATE eval_projection_queue SET revision=revision+1 WHERE experiment_id='copy-1'`); err != nil {
		t.Fatal(err)
	}
	h.request(t, "GET", base+cursor, nil, "", "", 409)
	h.request(t, "GET", series+"&cursor="+url.QueryEscape(*first.Page.NextCursor), nil, "", "", 409)
	if _, err = h.pool.Exec(ctx, `UPDATE eval_experiments SET deletion_requested_at=clock_timestamp(),state='cancelling',
 revision=revision+1,updated_at=greatest(clock_timestamp(),updated_at+interval '1 microsecond') WHERE experiment_id='copy-2'`); err != nil {
		t.Fatal(err)
	}
	fresh := apiDecode[results](t, h.request(t, "GET", "/v1/eval-experiments/"+e.ID+"/leaderboard", nil, "", "", 200))
	if len(fresh.Items) != 10 {
		t.Fatalf("expected 10 after stale and deleting experiments, got %d", len(fresh.Items))
	}
	for _, entry := range fresh.Items {
		if entry.ExperimentID == "copy-1" || entry.ExperimentID == "copy-2" {
			t.Fatalf("ineligible member %s", entry.ExperimentID)
		}
	}
}
