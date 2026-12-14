package public

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"

	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/auditservice"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/auditstoretest"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
)

func TestPublicOwnerAuditLists(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()
	pool := isolatedPublicPool(t, ctx)
	const owner = "user-1"
	seed := func(t *testing.T, projectID, auditID, ownerID string, metadata ...map[string]string) {
		labels := map[string]string{}
		if len(metadata) > 0 {
			labels = metadata[0]
		}
		t.Helper()
		_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{ProjectID: projectID, OwnerID: ownerID, Kind: projectstore.KindProject, Name: projectID, IdempotencyKey: projectID, RequestDigest: auditHandlerDigest(projectID)})
		if err != nil {
			t.Fatal(err)
		}
		revision := "r1"
		selection, _ := json.Marshal(auditservice.DraftSelection{Labels: labels, RequiredPlacementLabels: []string{}, Schema: auditservice.DraftSelectionSchema, Inputs: map[string]auditstore.ExactArtifact{"source": {Ref: contracts.ArtifactRef{Namespace: "source", Name: "input", Revision: &revision}, Digest: auditHandlerDigest("input"), MediaType: "text/plain", SizeBytes: 1}}, RuntimeLabels: []string{}})
		_, _, err = auditstoretest.NewStore(pool, artifactpgtest.NewStorage()).CreateDraft(ctx, auditstore.CreateDraftParams{AuditID: auditID, OwnerID: ownerID, ProjectID: projectID, Profile: auditstore.ProfileIdentity{Name: "page-profile", Version: "1", Digest: auditHandlerDigest("profile")}, ProfileSnapshot: json.RawMessage(`{"interaction":{}}`), InputSelection: selection, Limits: auditstore.Limits{MaxRounds: 1, BatchSize: 1, MaxItemsPerRound: 100, MaxItemsTotal: 100, MaxSubmittedRuns: 100, MaxItemRunAttempts: 1, MaxEvidenceBytes: 1 << 20}, IdempotencyKey: auditID, RequestDigest: auditHandlerDigest(auditID)})
		if err != nil {
			t.Fatal(err)
		}
	}
	for i := range 51 {
		seed(t, fmt.Sprintf("project-owner-%02d", i), fmt.Sprintf("audit-owner-%02d", i), owner)
	}
	for i := range 150 {
		seed(t, "project-owner-00", fmt.Sprintf("audit-extra-%03d", i), owner)
	}
	seed(t, "project-foreign", "audit-foreign", "user-foreign")
	seed(t, "project-deleting", "audit-deleting", owner)
	var err error
	var service *auditservice.Service
	fixture := newHandlerFixtureWithAuth(t, "../../config/testdata/valid",
		newTestAuthentication(t), mustTestOrigins(t), false, nil,
		func(dependencies *testServices) {
			credentials := newFakeManagedCredentials()
			service, err = auditservice.New(auditservice.Options{Storage: artifactpgtest.NewStorage(),
				Pool: pool, Profiles: dependencies.Config.(*config.Manager), CredentialGuard: credentials,
				TransactionLLMCredentials: runtimeconfigtest.TransactionLLMCredentialLookupFactoryFunc(
					func(pgx.Tx) (resolved.CredentialLookup, error) { return credentials, nil },
				),
			})
			if err != nil {
				t.Fatal(err)
			}
			dependencies.Audits = service
			dependencies.Projects = projectstore.NewPostgresStore(pool)
		},
	)

	for i := range 201 {
		projectID, auditID := fmt.Sprintf("project-owner-%02d", i%2), fmt.Sprintf("audit-owner-%02d", i%2)
		suffix := fmt.Sprintf("owner-%03d", i)
		seedPublicFindingSeverity(t, ctx, pool, owner, projectID, auditID, suffix, "high")
	}
	for _, pair := range []struct{ project, audit, owner string }{{"project-foreign", "audit-foreign", "user-foreign"}, {"project-deleting", "audit-deleting", owner}} {
		seedPublicPaginationFinding(t, ctx, pool, pair.owner, pair.project, pair.audit, pair.audit)
	}
	if _, _, err := projectstore.NewPostgresStore(pool).BeginDeletion(ctx, projectstore.BeginDeletionParams{OwnerID: owner, ProjectID: "project-deleting", ExpectedRevision: 1}); err != nil {
		t.Fatal(err)
	}
	document := loadPublicOpenAPI(t)
	router, err := gorillamux.NewRouter(document)
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"/v1/findings", "/v1/audits/audit-owner-00/findings"} {
		for _, severity := range []string{"high", "medium", "informational"} {
			res := serveAndValidatePublicContract(t, router, fixture.handler, newPublicContractRequest(http.MethodGet, path+"?verdict=needs_review&severity="+severity+"&limit=10", nil), true)
			var window struct {
				Items []json.RawMessage `json:"items"`
				Page  pageInfoResponse  `json:"page"`
			}
			if res.Code != 200 || json.Unmarshal(res.Body.Bytes(), &window) != nil || !window.Page.HasMore || (len(window.Items) > 0) != (severity == "high") {
				t.Fatalf("combined filters %s %s: %d %s", path, severity, res.Code, res.Body)
			}
		}
	}
	for _, list := range []struct {
		path, id string
		count    int
	}{{"/v1/audits", "auditId", 201}, {"/v1/findings?verdict=needs_review", "findingId", 201}} {
		t.Run(list.path, func(t *testing.T) {
			query, _ := url.Parse(list.path)
			values := query.Query()
			values.Set("limit", "50")
			seen := map[string]bool{}
			previousTime, previousID := "", ""
			var firstCursor string
			for {
				query.RawQuery = values.Encode()
				response := serveAndValidatePublicContract(t, router, fixture.handler, newPublicContractRequest(http.MethodGet, query.String(), nil), true)
				if response.Code != http.StatusOK {
					t.Fatalf("page status=%d: %s", response.Code, response.Body.String())
				}
				var page struct {
					Items []map[string]json.RawMessage `json:"items"`
					Page  pageInfoResponse             `json:"page"`
				}
				if err := json.Unmarshal(response.Body.Bytes(), &page); err != nil {
					t.Fatal(err)
				}
				for _, item := range page.Items {
					var id, auditID, createdAt string
					_ = json.Unmarshal(item[list.id], &id)
					_ = json.Unmarshal(item["auditId"], &auditID)
					_ = json.Unmarshal(item["createdAt"], &createdAt)
					if auditID == "audit-foreign" || auditID == "audit-deleting" || auditID == "audit-evaluation" || seen[id] {
						t.Fatalf("unowned/hidden/duplicate item %s in %s", id, list.path)
					}
					current, _ := time.Parse(time.RFC3339Nano, createdAt)
					previous, _ := time.Parse(time.RFC3339Nano, previousTime)
					if previousTime != "" && (current.After(previous) || (current.Equal(previous) && id >= previousID)) {
						t.Fatalf("non-descending keyset %s %s", createdAt, id)
					}
					seen[id] = true
					previousTime, previousID = createdAt, id
				}
				if !page.Page.HasMore {
					break
				}
				if page.Page.NextCursor == nil {
					t.Fatal("missing cursor")
				}
				if firstCursor == "" {
					firstCursor = *page.Page.NextCursor
				}
				values.Set("cursor", *page.Page.NextCursor)
			}
			if len(seen) != list.count {
				t.Fatalf("listed %d want %d", len(seen), list.count)
			}
			for _, other := range []string{"state=invalid", "limit=201", "cursor=bad", "auditRevision=1", "state=pending&state=pending"} {
				path := query.Path + "?" + other
				response := httptest.NewRecorder()
				fixture.handler.ServeHTTP(response, newPublicContractRequest(http.MethodGet, path, nil))
				if response.Code != http.StatusBadRequest {
					t.Fatalf("invalid query %s = %d", other, response.Code)
				}
			}
			altered := query.Query()
			altered.Set("cursor", firstCursor)
			if query.Path == "/v1/audits" {
				altered.Set("state", "draft")
			} else {
				altered.Set("auditState", "draft")
			}
			response := httptest.NewRecorder()
			fixture.handler.ServeHTTP(response, newPublicContractRequest(http.MethodGet, query.Path+"?"+altered.Encode(), nil))
			if response.Code != http.StatusBadRequest {
				t.Fatalf("cursor reused with changed filters=%d", response.Code)
			}
		})
	}
	for _, path := range []string{"/v1/audits?limit=200", "/v1/findings?limit=200&verdict=needs_review"} {
		response := serveAndValidatePublicContract(t, router, fixture.handler, newPublicContractRequest(http.MethodGet, path, nil), true)
		if response.Code != http.StatusOK {
			t.Fatalf("200-row page=%d: %s", response.Code, response.Body.String())
		}
		var page struct {
			Items []json.RawMessage `json:"items"`
			Page  pageInfoResponse  `json:"page"`
		}
		if err := json.Unmarshal(response.Body.Bytes(), &page); err != nil {
			t.Fatal(err)
		}
		if (len(page.Items) != 200 && !(strings.HasPrefix(path, "/v1/findings") && len(page.Items) == 199)) || !page.Page.HasMore || page.Page.NextCursor == nil {
			t.Fatalf("missing full-page sentinel: %d %+v", len(page.Items), page.Page)
		}
	}
	foreignFindings, err := service.ListOwnerFindings(ctx, auditstore.OwnerFindingListParams{OwnerID: "user-foreign", Limit: 200})
	if err != nil || len(foreignFindings.Items) != 1 || foreignFindings.Items[0].ProjectID != "project-foreign" {
		t.Fatalf("foreign owner's list: %+v %v", foreignFindings, err)
	}

	// A different owner cannot consume a cursor even with the same signing key.
	h := pageCursors{}
	cursor, err := h.encodePageCursor("owner-audits:"+owner+"::", time.Now().UTC().Format(time.RFC3339Nano), "audit-owner-00")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := h.decodePageCursor(cursor, "owner-audits:user-foreign::", 2); !errors.Is(err, errInvalidRequest) {
		t.Fatalf("owner-bound cursor=%v", err)
	}

	t.Run("review analytics", func(t *testing.T) {
		get := func(path string, dest any) {
			res := serveAndValidatePublicContract(t, router, fixture.handler, newPublicContractRequest(http.MethodGet, path, nil), true)
			if res.Code != 200 || json.Unmarshal(res.Body.Bytes(), dest) != nil {
				t.Fatalf("%s: %d %.240s", path, res.Code, res.Body)
			}
		}
		var first, second struct {
			auditstore.ReviewAnalytics
			Page pageInfoResponse `json:"page"`
		}
		get("/v1/review-analytics?limit=200", &first)
		if first.Selected != 201 || first.Priority != 201 || len(first.Items) != 200 || first.Page.NextCursor == nil {
			t.Fatalf("open %d priority %d rows %d", first.Selected, first.Priority, len(first.Items))
		}
		if len(first.Daily) != 7 || first.Daily[6].Date != first.AsOf.UTC().Format(time.DateOnly) || first.Current.Incoming != 201 {
			t.Fatalf("new issues should appear through today: %+v", first.Daily)
		}
		cursor := url.QueryEscape(*first.Page.NextCursor)
		get("/v1/review-analytics?limit=200&cursor="+cursor, &second)
		if len(second.Items) != 1 || !second.AsOf.Equal(first.AsOf) {
			t.Fatalf("missing continuation rows %d cutoff %s vs %s", len(second.Items), second.AsOf, first.AsOf)
		}
		for _, row := range first.Items {
			if row.ID == second.Items[0].ID {
				t.Fatal("repeated row")
			}
		}
		for _, path := range []string{"/v1/review-analytics?days=30&cursor=" + cursor, "/v1/review-analytics?group=age&value=bad", "/v1/review-analytics?group=cell&value=low", "/v1/check-efficiency?days=1", "/v1/check-efficiency?facet=type", "/v1/check-efficiency?group=check&facet=type&value="} {
			rec := httptest.NewRecorder()
			fixture.handler.ServeHTTP(rec, newPublicContractRequest(http.MethodGet, path, nil))
			if rec.Code != 400 {
				t.Fatalf("accepted %s", path)
			}
		}
		var costs auditstore.CheckEfficiency
		get("/v1/check-efficiency", &costs)
		if costs.Current.Checks != 0 || costs.Current.Amount != nil {
			t.Fatal("draft checks included")
		}
	})
	t.Run("evaluation discovery", func(t *testing.T) {
		runtime, err := json.Marshal(runtimeconfigtest.BuiltInRunSnapshot())
		if err != nil {
			t.Fatal(err)
		}
		for _, sample := range []string{"1", "2", "foreign", "3"} {
			who := owner
			if sample == "foreign" {
				who = "user-foreign"
			}
			project, audit, suffix := "project-eval-"+sample, "audit-eval-"+sample, "eval-"+sample
			labels := map[string]string{"purpose": "eval", "eval.id": "experiment", "eval.leg": "A", "eval.case": "case", "eval.sample": sample}
			if sample == "3" {
				labels["eval.id"] = "newer-experiment"
			}
			if sample == "2" {
				seed(t, project, "audit-ordinary", who)
			}
			seed(t, project, audit, who, labels)
			raw, _ := json.Marshal(labels)
			_, err = pool.Exec(ctx, `INSERT INTO workflow_runs(run_id, owner_id, project_id, workflow_name, workflow_version,
 workflow_schema_version, workflow_snapshot, runtime_labels, runtime_config_snapshot,
 scheduler_lane_class, state, state_reason_code, started_at, finished_at,metadata_labels)
VALUES ($1,$2,$3,'fixture','1','v1','{}','{}',$4::jsonb,
 'model','succeeded','done',now(),now(),$5::jsonb)`, "deleted-run-"+suffix, who, project, runtime, raw)
			if err != nil {
				t.Fatal(err)
			}
			seedPublicFindingSeverity(t, ctx, pool, who, project, audit, suffix, "high", publicCorrelationFingerprint())
		}

		for _, eval := range []bool{false, true} {
			projects, err := projectstore.NewPostgresStore(pool).List(ctx, projectstore.ListParams{OwnerID: owner, EvalOnly: eval, Limit: 100})
			if err != nil {
				t.Fatal(err)
			}
			got := map[string]bool{}
			for _, p := range projects {
				got[p.ProjectID] = true
			}
			if got["project-eval-1"] != eval || !got["project-eval-2"] || got["project-eval-foreign"] || got["project-owner-00"] == eval {
				t.Fatalf("evaluation=%t projects=%v", eval, got)
			}
		}
		type page struct {
			Items []struct {
				ProjectID  string
				AuditID    string
				Evaluation *auditstore.FindingEvaluation
			}
			Page pageInfoResponse
		}
		get := func(path string) page {
			t.Helper()
			response := serveAndValidatePublicContract(t, router, fixture.handler, newPublicContractRequest(http.MethodGet, path, nil), true)
			var result page
			if response.Code != 200 || json.Unmarshal(response.Body.Bytes(), &result) != nil {
				t.Fatalf("%s: %d %.500s", path, response.Code, response.Body.String())
			}
			return result
		}
		for _, path := range []string{"/v1/findings", "/v1/audits"} {
			for _, item := range get(path + "?limit=8").Items {
				if item.ProjectID == "project-eval-1" || item.ProjectID == "project-eval-3" || item.Evaluation != nil || item.ProjectID == "project-eval-2" && item.AuditID != "audit-ordinary" {
					t.Fatalf("leaked evaluation into %s: %+v", path, item)
				}
			}
			if got := get(path + "?scope=eval"); len(got.Items) != 3 {
				t.Fatalf("%s: expected three owned observations: %+v", path, got)
			}
		}
		// A source retains the Run's immutable evaluation attribution after
		// deletion. The following filtered pages must still include sample 1.
		tag, err := pool.Exec(ctx, `DELETE FROM workflow_runs WHERE run_id='deleted-run-eval-1'`)
		if err != nil || tag.RowsAffected() != 1 {
			t.Fatalf("delete evaluation Run: %s, %v", tag, err)
		}
		_, err = pool.Exec(ctx, `UPDATE project_finding_sources SET eval_context=NULL, eval_owner_id=NULL
 WHERE receipt_id='receipt-eval-1'`)
		if persistencepostgres.SQLState(err) != persistencepostgres.SQLStateCheckViolation {
			t.Fatalf("expected immutable evaluation attribution, got %v", err)
		}
		const filters = "/v1/findings?scope=eval&evalId=experiment&variant=A&caseId=case"
		first := get(filters + "&limit=1")
		if len(first.Items) != 1 || first.Items[0].Evaluation == nil || first.Items[0].Evaluation.Sample != "2" || first.Page.NextCursor == nil {
			t.Fatalf("first: %+v", first)
		}
		cursor := url.QueryEscape(*first.Page.NextCursor)
		second := get(filters + "&cursor=" + cursor)
		if len(second.Items) != 1 || second.Items[0].Evaluation.Sample != "1" || second.Page.HasMore {
			t.Fatalf("second: %+v", second)
		}
		if got := get(filters + "&sample=1&limit=1"); len(got.Items) != 0 || !got.Page.HasMore {
			t.Fatalf("sparse page %+v", got)
		}
		if got := get(filters + "&managedOnly=true"); len(got.Items) != 0 {
			t.Fatal("self-reported label became managed membership")
		}
		if got := get("/v1/projects/project-eval-1/findings"); len(got.Items) != 1 {
			t.Fatal("explicit Project lost its finding")
		}
		for _, path := range []string{"/v1/findings?scope=project&cursor=" + cursor, filters + "&sample=2&cursor=" + cursor, filters + "&caseId=x", filters + "&sample=", filters + "&managedOnly=1", "/v1/findings?evalId=experiment", "/v1/findings?scope=all", "/v1/findings?scope=eval&scope=eval", "/v1/projects/project-eval-1/audits?scope=project"} {
			res := httptest.NewRecorder()
			fixture.handler.ServeHTTP(res, newPublicContractRequest(http.MethodGet, path, nil))
			if res.Code != 400 {
				t.Fatalf("accepted %s: %d", path, res.Code)
			}
		}
		if got := get("/v1/projects?scope=eval&kind=project"); len(got.Items) != 3 {
			t.Fatalf("expected three eval projects: %+v", got)
		}
		if got := get("/v1/projects/project-eval-1/audits"); len(got.Items) != 1 {
			t.Fatal("missing explicit check")
		}
		id := seedPublicFindingSeverity(t, ctx, pool, owner, "project-eval-2", "audit-ordinary", "ordinary", "high", publicCorrelationFingerprint())
		if id != "finding-eval-2" {
			t.Fatalf("different canonical record %q", id)
		}
		for _, path := range []string{"/v1/findings?limit=8", filters} {
			count := 0
			for _, item := range get(path).Items {
				if item.ProjectID == "project-eval-2" {
					count++
				}
			}
			if count != 1 {
				t.Fatalf("expected mixed finding once in %s, got %d", path, count)
			}
		}

	})
	t.Run("review cohort and attribution", func(t *testing.T) {
		for _, stmt := range []string{
			`UPDATE audits SET baseline_snapshot=input_selection,state='completed', started_at=now(),finished_at=now(),llm_cost='{"currency":"USD","amount":"10.25","pricedCalls":"1","calls":"1","unknownReports":"0","historicalGap":false}' WHERE audit_id IN ('audit-owner-00','audit-foreign','audit-eval-1')`,
			`UPDATE audits SET baseline_snapshot=input_selection,state='failed',started_at=now(),finished_at=now(),llm_cost='{"currency":"USD","amount":"2","pricedCalls":"1","calls":"2","unknownReports":"0","historicalGap":false}' WHERE audit_id='audit-owner-01'`,
			`UPDATE project_findings SET analyst_verdict='true_positive',state='confirmed',analyst_severity='medium',assessed_at=created_at+interval '1 hour',actor_id='reviewer',rationale='test',revision=revision+1 WHERE finding_id='finding-owner-000'`,
		} {
			if _, err := pool.Exec(ctx, stmt); err != nil {
				t.Fatal(err)
			}
		}
		q := auditstore.AnalyticsQuery{OwnerID: owner, AsOf: time.Now().UTC().Add(48 * time.Hour), Days: 7, Group: "cell", Value: "high:medium", Order: "latest", Limit: 2}
		review, err := service.ReviewAnalytics(ctx, q)
		if err != nil {
			t.Fatal(err)
		}
		if review.Selected != 1 || review.Current.Confirmed != 1 || review.Current.MedianSeconds == nil || *review.Current.MedianSeconds != 3600 || review.CohortOpen != 200 || len(review.Matrix) != 1 {
			t.Fatalf("review %+v open %d selected %d", review.Current, review.CohortOpen, review.Selected)
		}
		q.Group, q.Value, q.Order = "check", "", "spend"
		cost, err := service.CheckEfficiency(ctx, q)
		if err != nil {
			t.Fatal(err)
		}
		c := cost.Current
		if c.Checks != 2 || c.Review != 200 || c.Confirmed != 1 || c.Partial != 1 || c.Amount == nil || *c.Amount != "12.25" || len(cost.Items) != 2 || cost.Items[0].Key != "audit-owner-00" {
			t.Fatalf("cost %+v items %+v", c, cost.Items)
		}
		q.BeforeScore, q.BeforeTie = cost.Continuation.Score, cost.Continuation.Tie
		next, err := service.CheckEfficiency(ctx, q)
		if err != nil || len(next.Items) != 1 || next.Items[0].Key != "audit-owner-01" {
			t.Fatalf("numeric cursor: %v %+v", err, next.Items)
		}
		t.Run("finished checks through the same UTC instant", func(t *testing.T) {
			cutoff := time.Now().UTC().Truncate(24*time.Hour).AddDate(0, 0, 120).Add(7*time.Hour + 21*time.Minute + 123*time.Microsecond)
			for _, days := range []int{7, 30} {
				prev := cutoff.AddDate(0, 0, -days)
				for _, offset := range []time.Duration{0, time.Microsecond} {
					if _, err := pool.Exec(ctx, `UPDATE audits SET finished_at=CASE audit_id WHEN 'audit-owner-00' THEN $1::timestamptz ELSE $2::timestamptz END
         WHERE audit_id IN ('audit-owner-00','audit-owner-01')`, cutoff.Add(offset), prev.Add(offset)); err != nil {
						t.Fatal(err)
					}
					q := auditstore.AnalyticsQuery{OwnerID: owner, AsOf: cutoff, Days: days, Group: "check", Order: "spend", Limit: 10}
					cost, err := service.CheckEfficiency(ctx, q)
					if err != nil {
						t.Fatal(err)
					}
					want := int64(1)
					if offset > 0 {
						want = 0
					}
					if cost.Current.Checks != want || cost.Previous.Checks != want || cost.Selected != want {
						t.Fatalf("%dd offset %v: current %d previous %d selected %d", days, offset, cost.Current.Checks, cost.Previous.Checks, cost.Selected)
					}
					q.Group, q.Order = "cohort", "oldest"
					linked, err := service.ReviewAnalytics(ctx, q)
					if err != nil || (want == 1 && linked.Selected == 0) || linked.Selected != cost.Current.Review+cost.Current.Evidence {
						t.Fatalf("pending cohort: %d vs %+v, %v", linked.Selected, cost.Current, err)
					}
				}
			}
		})
	})

	t.Run("review through the current UTC day", func(t *testing.T) {
		// Move the cutoff far enough beyond the fixture creation dates to
		// isolate decision times, including both ends of each comparison.
		today := time.Now().UTC().Truncate(24*time.Hour).AddDate(0, 0, 90)
		cutoff := today.Add(17 * time.Hour)
		for _, days := range []int{7, 30} {
			start := today.AddDate(0, 0, 1-days)
			prior := cutoff.AddDate(0, 0, -days)
			for i, at := range []time.Time{start, today, cutoff, cutoff.Add(time.Microsecond), prior, prior.Add(time.Microsecond)} {
				tag, err := pool.Exec(ctx, `UPDATE project_findings
					SET analyst_verdict='true_positive',state='confirmed',analyst_severity='medium',
					    assessed_at=$1,actor_id='reviewer',rationale='test',revision=revision+1
					WHERE finding_id=$2`, at, fmt.Sprintf("finding-owner-%03d", i+1))
				if err != nil || tag.RowsAffected() != 1 {
					t.Fatalf("seed decision: %v %v", tag, err)
				}
			}
			q := auditstore.AnalyticsQuery{OwnerID: owner, AsOf: cutoff, Days: days, Group: "cell", Value: "high:medium", Order: "latest", Limit: 10}
			read := func() auditstore.ReviewAnalytics {
				t.Helper()
				r, err := service.ReviewAnalytics(ctx, q)
				if err != nil {
					t.Fatal(err)
				}
				return r
			}
			r := read()
			if r.Current.Confirmed != 3 || r.Previous.Confirmed != 1 || r.Selected != 3 || len(r.Matrix) != 1 || r.Matrix[0].Count != 3 {
				t.Fatalf("%dd current %+v prior %+v cell %d matrix %+v", days, r.Current, r.Previous, r.Selected, r.Matrix)
			}
			if len(r.Daily) != days || r.Daily[0].Date != start.Format(time.DateOnly) || r.Daily[0].Reviewed != 1 ||
				r.Daily[days-1].Date != today.Format(time.DateOnly) || r.Daily[days-1].Reviewed != 2 {
				t.Fatalf("%dd dates %+v", days, r.Daily)
			}
			q.Group, q.Value = "day", today.Format(time.DateOnly)
			if day := read(); day.Selected != 2 || len(day.Items) != 2 {
				t.Fatalf("today: %d rows", day.Selected)
			}
			q.AsOf = today
			if midnight := read(); midnight.Selected != 1 || midnight.Daily[days-1].Reviewed != 1 {
				t.Fatalf("midnight: %d rows", midnight.Selected)
			}
		}
	})
}
