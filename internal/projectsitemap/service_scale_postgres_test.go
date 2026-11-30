//go:build !race

package projectsitemap

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/helpers/disktest"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
)

// This serial volume proof keeps the production operation deadline. The complete
// normal release unit pass runs it only with the explicit heavy-I/O opt-in;
// concurrency and lifecycle tests stay raced.
func TestPostgresSitemapSingleRunExceedsRemovedPublicationCaps(t *testing.T) {
	disktest.Require(t)
	artifactRuntime := artifactpgtest.NewRuntime()
	artifactHistory := artifactpostgres.DefaultHistoryPolicy()
	artifactStorage := artifactpgtest.NewConfigured(artifactRuntime, artifactHistory)

	pool := sitemapPool(t)
	ctx, cancel := context.WithTimeout(t.Context(), 8*time.Minute)
	defer cancel()
	createSitemapRun(t, ctx, pool, "producer")
	policy, err := artifactpostgres.NewHistoryPolicy(2, artifactpostgres.DefaultHistoryMaxBytes)
	if err != nil {
		t.Fatal(err)
	}
	artifactHistory = policy
	artifactStorage = artifactpgtest.NewConfigured(artifactRuntime, artifactHistory)
	// A realistic map of 300 annotated operations ensures the assertion measures
	// actual encoded publication bytes, rather than a synthetic byte counter.
	d := Empty()
	owner := Authority{SourceID: "owner", Kind: "manual"}
	d.Sources = append(d.Sources, Source{Provenance: owner.provenance(), Generation: 1, PolicyDigest: key(Projection)})
	note := strings.Repeat("A public route description. ", 140)
	index := newPlacementIndex(&d)
	for i := range 300 {
		path := fmt.Sprintf("/seed/%d", i)
		group, err := index.ensureGroup("https://example.test", "GET", path)
		if err != nil {
			t.Fatal(err)
		}
		group.Members = append(group.Members, Member{ID: memberID(group.Origin, group.Method, path), Path: path, Summaries: []Summary{}, Examples: []string{}, Evidence: []Evidence{}, Annotations: []Annotation{{Provenance: owner.provenance(), Note: note, Tags: []string{}}}})
	}
	data, err := encode(d)
	if err != nil {
		t.Fatal(err)
	}
	artifactsService := artifacts.NewService(artifactStorage.Repository(pool))
	scope, _ := artifacts.ProjectScope("project")
	if _, err := artifactsService.Create(ctx, scope, mapRef(), artifacts.Payload{MediaType: MediaType, Data: data}); err != nil {
		t.Fatal(err)
	}
	store, _ := artifactsService.Project("project")
	service := NewService(pool, artifactStorage)
	a := httpAuthority("producer")
	var bytesPublished int64
	var first Result
	for i := range 257 {
		result, err := service.Mutate(ctx, a, fmt.Sprintf("publish-%d", i), Mutation{Operation: "observe", Observations: []Observation{observation(fmt.Sprintf("/observed/%d", i))}})
		if err != nil {
			t.Fatalf("publication %d: %v", i, err)
		}
		if !result.Changed || result.Replayed {
			t.Fatalf("publication %d was not new", i)
		}
		if i == 0 {
			first = result
		}
		metadata, err := store.Metadata(ctx, result.Ref)
		if err != nil {
			t.Fatal(err)
		}
		bytesPublished += metadata.Size
	}
	if bytesPublished <= 256<<20 {
		t.Fatalf("only %d encoded bytes published", bytesPublished)
	}
	var retained int
	var retainedBytes int64
	if err := pool.QueryRow(ctx, `SELECT retained_revisions,retained_bytes FROM artifact_bindings WHERE scope_kind='project' AND scope_id='project' AND namespace='sitemap' AND name='map'`).Scan(&retained, &retainedBytes); err != nil {
		t.Fatal(err)
	}
	if retained != 2 || retainedBytes > policy.MaxBytes() {
		t.Fatalf("common history exceeded: %d / %d", retained, retainedBytes)
	}
	if _, err := readSitemap(service, ctx, "project", *first.Ref.Revision); !errors.Is(err, artifacts.ErrArtifactNotFound) {
		t.Fatalf("old unpinned source: %v", err)
	}
	t.Logf("single producer Run: accepted=257, encoded_publication_bytes=%d, retained_revisions=%d, retained_bytes=%d", bytesPublished, retained, retainedBytes)
}

func TestPostgresSitemapMaximumMapAnnotationReplay(t *testing.T) {
	pool := sitemapPool(t)
	ctx := t.Context()
	storage := artifactpgtest.NewConfigured(artifactpgtest.NewRuntime(), artifactpostgres.DefaultHistoryPolicy())
	document, data := sitemapMutationFixture(t, MaxMembers)
	scope, _ := artifacts.ProjectScope("project")
	service := artifacts.NewService(storage.Repository(pool))
	first, err := service.Create(ctx, scope, mapRef(), artifacts.Payload{MediaType: MediaType, Data: data})
	if err != nil {
		t.Fatal(err)
	}
	owner := Authority{OwnerID: "owner", ProjectID: "project", SourceID: "owner", Kind: "manual"}
	mutation := Mutation{Operation: "annotate", ExpectedRevision: *first.Ref.Revision, MemberIDs: []string{document.Groups[0].Members[0].ID}, Note: "Reviewed"}
	domain := NewService(pool, storage)
	start := time.Now()
	result, err := domain.Mutate(ctx, owner, "maximum-edit", mutation)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("maximum map: members=%d bytes=%d mutation_duration=%s", MaxMembers, len(data), time.Since(start))
	replay, err := domain.Mutate(ctx, owner, "maximum-edit", mutation)
	if err != nil || !replay.Replayed || *replay.Ref.Revision != *result.Ref.Revision {
		t.Fatal("lost exact replay", err)
	}
	if _, err := domain.Mutate(ctx, owner, "stale-edit", mutation); !errors.Is(err, ErrConflict) {
		t.Fatal("lost CAS", err)
	}
	view, err := readSitemap(domain, ctx, "project", "")
	if err != nil || view.Revision != *result.Ref.Revision {
		t.Fatal("bad current", err)
	}
}
