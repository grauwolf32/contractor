package projectsitemap

import (
	"fmt"
	"slices"
	"testing"
)

func TestRouteMatcherPreservesRouteSelection(t *testing.T) {
	const origin = "https://example.test"
	rules := []Rule{
		{Origin: origin, Method: "GET", Path: "/items/{id}/details"},
		{Origin: origin, Method: "GET", Path: "/items/{id}/details", SourceID: "another-source"},
		{Origin: origin, Method: "GET", Path: "/items/{name}/details"},
		{Origin: origin, Method: "GET", Path: "/items/latest/details"},
		{Origin: origin, Method: "POST", Path: "/items/{id}/details"},
		{Origin: origin, Method: "GET", Path: "/literal/ab{id}/details"},
	}
	for _, reverse := range []bool{false, true} {
		if reverse {
			slices.Reverse(rules)
		}
		matcher := newRouteMatcher(rules)
		for _, tc := range []struct {
			origin, method, path, want string
			ambiguous                  bool
		}{
			{origin, "GET", "/items/latest/details", "/items/latest/details", false},
			{origin, "GET", "/items/123/details", "/items/123/details", true},
			{origin, "POST", "/items/123/details", "/items/{id}/details", false},
			{origin, "DELETE", "/items/123/details", "/items/123/details", false},
			{"https://other.test", "GET", "/items/123/details", "/items/123/details", false},
			{origin, "GET", "/items//details", "/items//details", false},
			{origin, "GET", "/items/123/details/", "/items/123/details/", false},
			{origin, "GET", "/literal/ab123/details", "/literal/ab123/details", false},
		} {
			if route, ambiguous := matcher.routeFor(tc.origin, tc.method, tc.path); route != tc.want || ambiguous != tc.ambiguous {
				t.Fatalf("%+v: route=%q ambiguous=%t", tc, route, ambiguous)
			}
		}
		var matches []string
		matcher.eachMatch(origin, "GET", "/items/123/details", func(path string) { matches = append(matches, path) })
		slices.Sort(matches)
		if !slices.Equal(matches, []string{"/items/{id}/details", "/items/{id}/details", "/items/{name}/details"}) {
			t.Fatalf("ambiguity candidates: %v", matches)
		}
	}
	duplicates := newRouteMatcher([]Rule{{Origin: origin, Method: "GET", Path: "/{id}"}, {Origin: origin, Method: "GET", Path: "/{id}", SourceID: "other"}})
	if route, ambiguous := duplicates.routeFor(origin, "GET", "/123"); route != "/{id}" || ambiguous {
		t.Fatalf("duplicate identities: %s %t", route, ambiguous)
	}
}

func routeScaleFixture() ([]Rule, []string) {
	rules := make([]Rule, MaxRules)
	for i := range rules {
		rules[i] = Rule{Origin: "https://example.test", Method: "GET", Path: fmt.Sprintf("/api/v1/type-%d/{id}/details", i)}
	}
	paths := make([]string, MaxMembers)
	for i := range paths {
		paths[i] = fmt.Sprintf("/api/v1/other-%d/%d/details", i%10000, i)
	}
	return rules, paths
}

func TestRouteMatcherMaximumCardinalityAllocationBudget(t *testing.T) {
	rules, paths := routeScaleFixture()
	allocations := testing.AllocsPerRun(1, func() {
		matcher := newRouteMatcher(rules)
		for _, path := range paths {
			if route, ambiguous := matcher.routeFor("https://example.test", "GET", path); route != path || ambiguous {
				t.Fatal("unmatched route changed")
			}
		}
	})
	// Includes compilation. The previous nested splits needed 25.6M allocations.
	if limit := float64(MaxMembers + 4*MaxRules + 100); allocations > limit {
		t.Fatalf("allocations %.0f exceed linear budget %.0f", allocations, limit)
	}
}

func BenchmarkRouteMatcherMaximumCardinality(b *testing.B) {
	rules, paths := routeScaleFixture()
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		matcher := newRouteMatcher(rules)
		for _, path := range paths {
			if route, ambiguous := matcher.routeFor("https://example.test", "GET", path); route != path || ambiguous {
				b.Fatal("unmatched route changed")
			}
		}
	}
}
