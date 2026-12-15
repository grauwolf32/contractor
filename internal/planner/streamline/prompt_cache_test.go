package streamline

import "testing"

func TestPromptCachePlannerPhases(t *testing.T) {
	s := newExecutionState(Limits{MaxModelCalls: 3, MaxTokens: 500})
	for i, phase := range []string{"main", "main", "compaction"} {
		if err := s.beforeModel(phase, "model"); err != nil {
			t.Fatal(err)
		}
		_, err := s.afterModel(&modelUsage{PromptTokenCount: 100, CandidatesTokenCount: 1, TotalTokenCount: 101, CachedContentTokenCount: []int32{0, 80, 40}[i]}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
	}
	m := s.report("planner", 0, nil).Metrics
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
	if m.PromptCache["main"].Hits != 1 || m.PromptCache["main"].CachedInputTokens != 80 || m.PromptCache["compaction"].CachedInputTokens != 40 || *m.TotalTokens != 303 {
		t.Fatalf("logical usage: %+v", m)
	}
}
