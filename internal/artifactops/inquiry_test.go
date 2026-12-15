package artifactops

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedSelectQuestion(t *testing.T) {
	raw := contractstest.ReadFile(t, "api", "testdata", "inquiry-menu.json")
	var m inquiryMenu
	if !decodeResearch(raw, &m) {
		t.Fatal("menu")
	}
	check := func(want string, count int) {
		t.Helper()
		data, err := SelectQuestion(tableJSON(t, m))
		var d inquiryDecision
		if err != nil || json.Unmarshal(data, &d) != nil || d.Kind != "ask" || !d.State.SameExact(m.State) || d.Question != want || len(d.Predictions) != count {
			t.Fatalf("%s %v", data, err)
		}
		if count > 0 && d.Predictions[0] != (inquiryPrediction{"Moved", "Yes"}) {
			t.Fatal("order")
		}
	}
	q := m.Questions[1].Question
	check(q, 3)
	m.Questions[0], m.Questions[1] = m.Questions[1], m.Questions[0]
	check(q, 3)
	m.Questions[0].Groups = []answerGroup{{[]int{1, 2}, "Yes"}, {[]int{3}, "No"}}
	m.Questions = append(m.Questions, menuQuestion{"Another?", []answerGroup{{[]int{1}, "Yes"}, {[]int{2}, "No"}, {[]int{3}, "Later"}}})
	check("Another?", 3)
	m.Hypotheses = []string{}
	for i := range m.Questions {
		m.Questions[i].Groups = []answerGroup{}
	}
	check("Another?", 0)
	for _, r := range [][2]string{{"2, 1", "1, 1"}, {"2, 1", "2, 3"}, {"2, 1", "0, 1"}, {"2, 1", "4, 1"}, {"Delayed", "Moved"}, {"Delayed", strings.Repeat("x", 1025)}, {"rev-1", " "}, {"No", "Yes"}, {"menu", "stop"}, {`"kind":`, `"kind":"menu","kind":`}, {"groups", "Groups"}, {"[1]", "[]"}} {
		if _, err := SelectQuestion(bytes.ReplaceAll(raw, []byte(r[0]), []byte(r[1]))); err == nil {
			t.Errorf("accepted %q", r[0])
		}
	}
	if _, err := SelectQuestion(append(raw, bytes.Repeat([]byte(" "), MaxResearchBytes)...)); err == nil {
		t.Fatal("accepted oversized menu")
	}
}
