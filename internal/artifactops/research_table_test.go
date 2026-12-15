package artifactops

import (
	"bytes"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func tableJSON(t *testing.T, data any) []byte {
	t.Helper()
	buf, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	return buf
}

func tableExample(t *testing.T) (researchTable, []byte) {
	t.Helper()
	read := func(k string) []byte {
		return contractstest.ReadFile(t, "api", "testdata", "research-table", k+".json")
	}
	data, err := PredictResearch(read("registry"), read("vocabulary"), read("rules"), read("menu"))
	var table researchTable
	if err != nil || !decodeResearch(data, &table) {
		t.Fatal(err)
	}
	return table, data
}

func answerFor(t *testing.T, data []byte, id string, x any) []byte {
	t.Helper()
	return tableJSON(t, tableAnswer{"contractor.research.answer.v1", contentdigest.Bytes(data), id, tableJSON(t, x)})
}

func compareTable(t *testing.T, raw []byte, hard, soft [][]byte) comparison {
	t.Helper()
	data, err := CompareResearch(raw, hard, soft)
	var c comparison
	if err != nil || json.Unmarshal(data, &c) != nil {
		t.Fatal(err)
	}
	return c
}

func TestSharedResearchTableLoop(t *testing.T) {
	table, data := tableExample(t)
	if table.Checks[0].Predictions["H4"].Outside == nil || table.Checks[2].Predictions["H4"].Unknown == nil || *table.Versions[3].Parent != "H1" || table.Versions[3].Revision != 4 {
		t.Fatal(string(data))
	}
	first := compareTable(t, data, nil, nil)
	if first.Choice != "priority" || first.Pairs != 2 || first.Kind != "discriminate" || len(first.Open) != 1 || first.Open[0] != "H1" {
		t.Fatal(first)
	}
	a := answerFor(t, data, first.Choice, "air")
	second := compareTable(t, data, [][]byte{a}, nil)
	if len(second.Excluded) != 1 || second.Excluded[0] != "H3" || second.Pairs != 0 || second.Kind != "verify" || second.Choice != "routine" {
		t.Fatal(second)
	}
	b := answerFor(t, data, "routine", "rail")
	d := answerFor(t, data, "local", "road")
	third := compareTable(t, data, [][]byte{a, b}, [][]byte{b, d})
	if third.Observations != 3 || third.Choice != "remote" || len(third.Excluded) != 1 || len(third.Classes) != 2 || third.Classes[1].Mixed != 1 {
		t.Fatal(third)
	}
	fourth := compareTable(t, data, [][]byte{a}, [][]byte{b, d, answerFor(t, data, "remote", "road")})
	if fourth.Kind != "stop" || fourth.Choice != "" || fourth.Observations != 4 {
		t.Fatal(fourth)
	}
	// Correcting a retained selection restores previously excluded versions.
	next := compareTable(t, data, [][]byte{answerFor(t, data, first.Choice, "road")}, nil)
	if len(next.Classes) != 1 || next.Classes[0].Members[0] != "H3" || len(next.Excluded) != 2 || next.Kind != "verify" {
		t.Fatal(next)
	}
	for i, bad := range [][][]byte{{b, answerFor(t, data, "routine", "air")}, {answerFor(t, data, "routine", false)}, {answerFor(t, data, "missing", "air")}, {answerFor(t, []byte("other"), "routine", "rail")}, {a}} {
		if out, err := CompareResearch(data, nil, bad); err == nil || out != nil {
			t.Fatal(i)
		}
	}
}

func TestSharedResearchTableDifferentDomains(t *testing.T) {
	read := func(k string) []byte {
		return contractstest.ReadFile(t, "api", "testdata", "research-table", k+".json")
	}
	// A new task has different fields, conditions, outcome types and meaning.
	var s ResearchRegistry
	if !decodeResearch(read("registry"), &s) {
		t.Fatal("snapshot")
	}
	s.Fields = map[string]string{"reviewers": "Number of reviews"}
	s.AuditID = "audit_documents"
	s.Hypotheses = s.Hypotheses[:3]
	for i, text := range []string{"Determine publication state", "With at least two reviews it is pending", "With exactly two reviews it is published"} {
		h := &s.Hypotheses[i]
		h.Statement = text
		h.Scope = map[string]string{"domain": "document"}
	}
	registry := tableJSON(t, s)
	vocab := []byte(`{"schema":"contractor.research.vocabulary.v1","goal":"Determine the document state","types":{"reviewers":"integer"},"outcomes":{"pending":0,"published":false,"other":"0"}}`)
	a := expectations{Schema: "contractor.research.expectations.v1", Registry: contentdigest.Bytes(registry), Vocabulary: contentdigest.Bytes(vocab)}
	for i, op := range []string{"gt", "ge", "eq"} {
		a.Rules = append(a.Rules, expectation{Key: s.Hypotheses[i].Key, Scope: []condition{}, Cases: []outcomeCase{{When: []condition{{"reviewers", op, []byte("2")}}, Expect: []string{"other", "pending", "published"}[i]}}})
	}
	menu := []byte(`{"schema":"contractor.research.questions.v1","checks":[{"id":"publish","question":"State with two reviews?","group":"editor","channel":"fact","outcomes":["pending","published","other"],"values":{"reviewers":2}}]}`)
	data, err := PredictResearch(registry, vocab, tableJSON(t, a), menu)
	if err != nil {
		t.Fatal(err)
	}
	c := compareTable(t, data, nil, nil)
	if c.Pairs != 1 || c.Choice != "publish" || len(c.Open) != 1 {
		t.Fatal(c)
	}
	for i, value := range []any{0, false, "0"} {
		c = compareTable(t, data, [][]byte{answerFor(t, data, "publish", value)}, nil)
		if i < 2 && (len(c.Classes) != 1 || c.Classes[0].Members[0] != fmt.Sprintf("H%d", i+2)) {
			t.Fatal(c)
		}
		if i == 2 && (c.Kind != "expand" || len(c.Classes) != 0 || len(c.Excluded) != 2) {
			t.Fatal(c)
		}
	}
	for _, wrong := range []string{"true", "2.1", "null", "2147483648", "{}", "\"2\""} {
		if _, err := PredictResearch(registry, vocab, tableJSON(t, a), bytes.Replace(menu, []byte(`"reviewers":2`), []byte(`"reviewers":`+wrong), 1)); err == nil {
			t.Fatal(wrong)
		}
	}
	a.Rules[1].Cases = append(a.Rules[1].Cases, a.Rules[2].Cases[0])
	data, err = PredictResearch(registry, vocab, tableJSON(t, a), menu)
	if err != nil || !bytes.Contains(data, []byte("conflicting consequences")) {
		t.Fatal(string(data), err)
	}
	if _, err = PredictResearch(registry, append(vocab, ' '), tableJSON(t, a), menu); err == nil {
		t.Fatal("wrong vocabulary digest")
	}
}

func TestSharedResearchTableBoundsAndFlatPool(t *testing.T) {
	table, _ := tableExample(t)
	for i := range table.Versions {
		table.Versions[i].Parent = nil
	}
	for i := len(table.Versions); i < MaxRegistryVersions; i++ {
		key := fmt.Sprintf("copy%d", i)
		table.Versions = append(table.Versions, tableVersion{key, key, 1, nil})
		for _, q := range table.Checks {
			q.Predictions[key] = q.Predictions["H2"]
		}
	}
	for i := len(table.Checks); i < MaxTreeQuestions; i++ {
		q := table.Checks[1]
		q.ID = fmt.Sprintf("q%d", i)
		table.Checks = append(table.Checks, q)
	}
	data := tableJSON(t, table)
	c := compareTable(t, data, nil, nil)
	if c.Pairs != 2 || len(c.Classes) != 3 || len(c.Classes[0].Members) != 13 {
		t.Fatal(c)
	}
	allOpen := table
	for _, q := range allOpen.Checks {
		for _, v := range allOpen.Versions {
			q.Predictions[v.Key] = prediction{Unknown: &table.Goal}
		}
	}
	if result := compareTable(t, tableJSON(t, allOpen), nil, nil); result.Kind != "clarify" || result.Choice != "" || len(result.Open) != MaxRegistryVersions {
		t.Fatal(result)
	}
	for i, alter := range []func(*researchTable){
		func(x *researchTable) { x.Versions[0].Parent = &x.Versions[0].Key },
		func(x *researchTable) { x.Versions = append(x.Versions, x.Versions[0]) },
		func(x *researchTable) { x.Checks = append(x.Checks, x.Checks[0]) },
		func(x *researchTable) { delete(x.Checks[0].Predictions, "H1") },
		func(x *researchTable) { x.Checks[0].Predictions["H1"] = prediction{} },
		func(x *researchTable) {
			x.Checks[0].Predictions["H1"] = prediction{Unknown: &x.Goal, Value: []byte("0")}
		},
		func(x *researchTable) { x.Checks[0].Outcomes[0] = []byte("null") },
		func(x *researchTable) { x.Checks[0].ID = x.Checks[1].ID },
	} {
		var x researchTable
		if !decodeResearch(data, &x) {
			t.Fatal(i)
		}
		alter(&x)
		if _, err := CompareResearch(tableJSON(t, x), nil, nil); err == nil {
			t.Fatal(i)
		}
	}
	if _, err := CompareResearch(append(data, bytes.Repeat([]byte(" "), MaxResearchBytes)...), nil, nil); err == nil {
		t.Fatal("bytes")
	}
}

func TestSharedResearchTableProjectionDoesNotChoose(t *testing.T) {
	table, data := tableExample(t)
	pin := contentdigest.Bytes(data)
	scores := table.project(pin, nil, nil)
	report := table.compare(pin, nil)
	if scores.Kind != "" || scores.Choice != "" || scores.Reason != "" || scores.Pairs != 0 || report.Choice == "" {
		t.Fatal("action leaked into score projection")
	}
	report.Kind, report.Choice, report.Reason, report.Pairs = "", "", "", 0
	if !bytes.Equal(tableJSON(t, scores), tableJSON(t, report)) {
		t.Fatal("choice changed comparison")
	}
}
