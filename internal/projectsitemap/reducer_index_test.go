package projectsitemap

import (
	"errors"
	"fmt"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
)

func TestSitemapPlacementIndexGrowthMovementAndLimits(t *testing.T) {
	d := sitemapIndexFixture(1)
	index := newPlacementIndex(&d)
	original := d.Groups[0].Members[0]
	// Force Groups backing-array growth, then find the original by position.
	for i := range 512 {
		if _, err := index.ensureGroup("https://example.test", "GET", fmt.Sprintf("/new/%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	target, _ := index.ensureGroup("https://example.test", "GET", "/new/0")
	moved, err := index.ensureMember(target, original.Path)
	if err != nil || !reflect.DeepEqual(*moved, original) || len(d.Groups[0].Members) != 0 {
		t.Fatalf("move after group growth: %v", err)
	}
	for i := 1; i < MaxGroupMembers; i++ {
		if _, err := index.ensureMember(target, fmt.Sprintf("/added/%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	if got, err := index.ensureMember(target, original.Path); err != nil || got.ID != original.ID {
		t.Fatalf("existing member at capacity: %v", err)
	}
	if _, err := index.ensureMember(target, "/overflow"); !errors.Is(err, ErrConflict) {
		t.Fatalf("group overflow: %v", err)
	}
	// Deleting a member shifts later positions inside its group. The index
	// stores only its group location, so a second move still finds the right one.
	other := target.Members[1]
	for _, member := range []Member{original, other} {
		if got, err := index.ensureMember(&d.Groups[0], member.Path); err != nil || !reflect.DeepEqual(*got, member) {
			t.Fatalf("move after slice deletion: %v", err)
		}
	}
	if len(index.members) != MaxGroupMembers {
		t.Fatalf("moves changed inventory: %d", len(index.members))
	}
	if err := validateDocument(d); err != nil {
		t.Fatal(err)
	}
}

func TestSitemapPlacementIndexAtDocumentLimits(t *testing.T) {
	d := sitemapIndexFixture(MaxGroups)
	for i := range d.Groups {
		g := &d.Groups[i]
		for j := 1; j < MaxMembers/MaxGroups; j++ {
			path := fmt.Sprintf("%s/extra/%d", g.Route, j)
			g.Members = append(g.Members, Member{ID: memberID(g.Origin, g.Method, path), Path: path,
				Summaries: []Summary{}, Examples: []string{}, Evidence: []Evidence{}, Annotations: []Annotation{}})
		}
	}
	if err := validateDocument(d); err != nil {
		t.Fatal(err)
	}
	index := newPlacementIndex(&d)
	if _, err := index.ensureGroup("https://example.test", "GET", "/new"); !errors.Is(err, ErrConflict) {
		t.Fatalf("group limit: %v", err)
	}
	if _, err := index.ensureMember(&d.Groups[0], "/new"); !errors.Is(err, ErrConflict) {
		t.Fatalf("member limit: %v", err)
	}
	for range 2 {
		moving := d.Groups[1].Members[0]
		got, err := index.ensureMember(&d.Groups[0], moving.Path)
		if err != nil || !reflect.DeepEqual(*got, moving) {
			t.Fatalf("move at global capacity: %v", err)
		}
	}
	if len(index.members) != MaxMembers {
		t.Fatal("move changed total membership")
	}
	if err := validateDocument(d); err != nil {
		t.Fatal(err)
	}
}

func sitemapIndexFixture(groups int) Document {
	d := Empty()
	for i := range groups {
		path := fmt.Sprintf("/route/%05d", i)
		if i < 2 {
			path = fmt.Sprintf("/bucket/%d", i)
		}
		origin, method := "https://example.test", "GET"
		d.Groups = append(d.Groups, Group{
			ID: groupID(origin, method, path), Origin: origin, Method: method, Route: path,
			Structural: []StructuralValue{}, Declarations: []Declaration{},
			Members: []Member{{ID: memberID(origin, method, path), Path: path,
				Summaries: []Summary{}, Examples: []string{}, Evidence: []Evidence{}, Annotations: []Annotation{}}},
		})
	}
	return d
}

func BenchmarkSitemapRegroup(b *testing.B) {
	for _, size := range []int{1000, 5000, MaxGroups} {
		b.Run(fmt.Sprint(size), func(b *testing.B) {
			d := sitemapIndexFixture(size)
			if err := validateDocument(d); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				if err := regroup(&d); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestPostgresSitemapIndexedRegroupAtGroupLimit(t *testing.T) {
	pool := sitemapPool(t)
	storage := artifactpgtest.NewStorage()
	ctx := t.Context()
	d := sitemapIndexFixture(MaxGroups)
	id := d.Groups[0].Members[0].ID
	owner := Authority{SourceID: "owner", Kind: "manual", OwnerID: "owner", ProjectID: "project"}
	// Preserve manual metadata and a concrete declaration through a merge.
	d.Sources = append(d.Sources, Source{Provenance: owner.provenance(), Generation: 1, PolicyDigest: key(Projection)})
	d.Groups[0].Members[0].Annotations = []Annotation{{Provenance: owner.provenance(), Note: "keep", Tags: []string{"retained"}}}
	d.Groups[0].Declarations = []Declaration{{Provenance: owner.provenance(), Pointer: "manual", Parameters: []string{}}}
	d.Markers = append(d.Markers, Marker{ID: "selected", Members: []string{id}, Provenance: owner.provenance()})
	before := d.Groups[0].Members[0]
	data, err := encode(d)
	if err != nil {
		t.Fatal(err)
	}
	service := NewService(pool, storage)
	scope, _ := artifacts.ProjectScope("project")
	if _, err := artifacts.NewService(storage.Repository(pool)).Create(ctx, scope, mapRef(), artifacts.Payload{MediaType: MediaType, Data: data}); err != nil {
		t.Fatal(err)
	}
	rules := owner
	rules.SourceID = "rules"
	command := Mutation{Operation: "replace-source", Source: &SourceUpdate{SourceID: rules.SourceID, Rules: []Rule{{
		SourceID: rules.SourceID, Origin: "https://example.test", Method: "GET", Path: "/bucket/{id}", Parameters: []string{}, Structural: []StructuralParameter{},
	}}}}
	result, err := service.Mutate(ctx, rules, "indexed-regroup", command)
	if err != nil {
		t.Fatal(err)
	}
	view, err := readSitemap(service, ctx, "project", *result.Ref.Revision)
	if err != nil {
		t.Fatal(err)
	}
	count, retained := 0, false
	for _, g := range view.Document.Groups {
		count += len(g.Members)
		for _, member := range g.Members {
			if member.ID == id {
				retained = reflect.DeepEqual(member, before) && g.Route == "/bucket/{id}"
			}
		}
	}
	if count != MaxGroups || !retained || !reflect.DeepEqual(d.Markers, view.Document.Markers) {
		t.Fatalf("regroup lost membership/selection: count=%d retained=%t", count, retained)
	}
	replay, err := service.Mutate(ctx, rules, "indexed-regroup", command)
	if err != nil || !replay.Replayed || !reflect.DeepEqual(result.Ref, replay.Ref) {
		t.Fatalf("replay: %+v / %v", replay, err)
	}
}
