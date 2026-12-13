package projectsitemap

import (
	"fmt"
	"slices"
	"testing"
)

func TestPlacementIndexSurvivesGroupGrowthAndMemberMoves(t *testing.T) {
	document := Empty()
	index := newPlacementIndex(&document)
	source, err := index.ensureGroup("https://example.test", "GET", "/old")
	if err != nil {
		t.Fatal(err)
	}
	for i := range MaxGroupMembers {
		if _, err := index.ensureMember(source, fmt.Sprintf("/members/%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	for i := range MaxGroupMembers {
		target, err := index.ensureGroup("https://example.test", "GET", fmt.Sprintf("/new/%d", i))
		if err != nil {
			t.Fatal(err)
		}
		member, err := index.ensureMember(target, fmt.Sprintf("/members/%d", i))
		if err != nil {
			t.Fatal(err)
		}
		member.Omitted = uint64(i)
	}
	if len(document.Groups[0].Members) != 0 || len(index.members) != MaxGroupMembers {
		t.Fatal("move duplicated members")
	}
	for id, position := range index.members {
		group := &document.Groups[position]
		member := group.Members[slices.IndexFunc(group.Members, func(m Member) bool { return m.ID == id })]
		if member.ID != id || member.Omitted != uint64(position-1) {
			t.Fatal("stale location after relocation")
		}
	}
}

func TestCanonicalSortKeysAreComputedOnce(t *testing.T) {
	values := []string{"z", "c", "b", "a"}
	calls := 0
	sortByKey(values, func(s string) string { calls++; return s })
	if calls != len(values) || values[0] != "a" || values[3] != "z" {
		t.Fatal(values, calls)
	}
}
