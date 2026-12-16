//go:build integration

package privateartifacts

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/findingintake"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runtimewire"
)

func TestAssistantViewsPostgres(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPrivateArtifactPool(t, ctx)
	storage := artifactpgtest.NewStorage()
	for i, id := range []string{"a-project", "b-project", "outside"} {
		owner := "user-1"
		if i == 2 {
			owner = "user-2"
		}
		_, _, err := projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{ProjectID: id, OwnerID: owner, Kind: projectstore.KindProject, Name: id, IdempotencyKey: id, RequestDigest: "sha256:" + strings.Repeat("a", 64)})
		if err != nil {
			t.Fatal(err)
		}
	}
	id := "a-project"
	project, _ := artifacts.NewService(storage.Repository(pool)).Project(id)
	var revision string
	for _, name := range []string{"guide", "memory.guide", "guide-2", "guide-3", "guide-4", "guide-5", "guide-6", "guide-7"} {
		result, err := project.Write(ctx, artifacts.ArtifactRef{Namespace: "docs", Name: name}, artifacts.Payload{MediaType: "text/markdown", Data: []byte("secret contents")}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if name == "guide-7" {
			revision = *result.Ref.Revision
		}
	}
	global := findingintake.AssistantScope{Owner: "user-1", AsOf: time.Date(2026, 12, 17, 14, 30, 0, 0, time.UTC)}
	local := global
	local.Project = &id
	check := func(s findingintake.AssistantScope, q assistantQuery) assistantView {
		t.Helper()
		if !q.valid() {
			t.Fatal(q)
		}
		v, err := readAssistantView(ctx, s, pool, storage, q)
		if err != nil {
			t.Fatalf("%s: %v", q.Tool, err)
		}
		raw, _ := json.Marshal(v)
		if strings.Contains(string(raw), "outside") || strings.Contains(string(raw), "secret contents") || strings.Contains(string(raw), "memory.guide") {
			t.Fatal("scope or projection leak")
		}
		if err := runtimewire.EncodeDomain(v, new(pb.AssistantView), maxAssistantViewBytes, maxAssistantViewBytes+rpcEnvelopeBytes); err != nil {
			t.Fatal(err)
		}
		return v
	}
	if len(check(global, assistantQuery{Tool: contracts.AssistantProjects}).Rows) != 2 || len(check(local, assistantQuery{Tool: contracts.AssistantProjects, Query: "b-pro"}).Rows) != 0 {
		t.Fatal("directory scope")
	}
	if !check(local, assistantQuery{Tool: contracts.AssistantMaterials}).More {
		t.Fatal("lookahead")
	}
	v := check(local, assistantQuery{Tool: contracts.AssistantMaterials, Query: "GUide", Category: "docs", Revision: revision})
	if len(v.Rows) != 1 || v.Rows[0].Cells[0] != "docs/guide-7" || v.More {
		t.Fatal("filter after limit")
	}
	for _, tool := range []string{contracts.AssistantReport, contracts.AssistantAnalytics, contracts.AssistantChecks, contracts.AssistantReview, contracts.AssistantRuns} {
		for i, s := range []findingintake.AssistantScope{local, global} {
			got := check(s, assistantQuery{Tool: tool, Days: []int{7, 30}[i]})
			if len(got.Metrics) == 0 || len(got.Metrics) > 12 || got.Scope != []string{"project", "allProjects"}[i] {
				t.Fatalf("invalid %s metrics: %+v", tool, got)
			}
		}
	}
	check(global, assistantQuery{Tool: contracts.AssistantEvals})
	for _, tool := range []string{contracts.AssistantFacts, contracts.AssistantFindings, contracts.AssistantHypotheses, contracts.AssistantBreakdown} {
		for _, scope := range []findingintake.AssistantScope{local, global} {
			page := check(scope, assistantQuery{Tool: tool, Page: 1})
			if len(page.Metrics) != 4 || len(page.Columns) != 6 {
				t.Fatal(page)
			}
		}
		for _, q := range []assistantQuery{{Tool: tool, Page: 0}, {Tool: tool, Page: 65}, {Tool: tool, Page: 1, Query: "outside"}, {Tool: tool, Page: 2}, {Tool: tool, Page: 1, Revision: "100"}} {
			if q.valid() {
				t.Fatal("invalid register query", q)
			}
		}
	}
	for _, pair := range []struct {
		s    findingintake.AssistantScope
		tool string
	}{{global, contracts.AssistantMaterials}, {local, contracts.AssistantEvals}} {
		if _, err := readAssistantView(ctx, pair.s, pool, storage, assistantQuery{Tool: pair.tool}); err == nil {
			t.Fatal("missing boundary")
		}
	}
	for _, q := range []assistantQuery{{Tool: "invalid"}, {Tool: contracts.AssistantAnalytics, Days: 8}, {Tool: contracts.AssistantReport, Days: 7, Query: "anything"}, {Tool: contracts.AssistantProjects, Query: strings.Repeat("a", 129)}} {
		if q.valid() {
			t.Fatal("query accepted")
		}
	}
}
