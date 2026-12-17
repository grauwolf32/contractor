package capacitysmoke

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func sampleReport() Report {
	at := time.Date(2026, 12, 17, 0, 0, 0, 0, time.UTC)
	run := func(key, id, outcome string) Run {
		return Run{Key: key, ID: id, Outcome: outcome, Submitted: &at, Accepted: &at, Terminal: &at}
	}
	return Report{
		Scenario: "worker", Revision: strings.Repeat("a", 40), FixtureDigest: "sha256:" + strings.Repeat("b", 64),
		Machine: "linux/amd64", Backend: "postgresql", Seed: 1, DatabaseAvailable: true,
		Limits: Limits{
			PoolSize: 4, Lanes: 2, Slots: 4, SlotsPerStage: 1, ExpectedRuns: 2,
			Labels: []string{"fixture:local"}, ProfileIDs: []string{"model@1"},
			ProfileLimits: map[string]int{"model@1": 1},
		},
		Runs:    []Run{run("key-one", "run_one", "succeeded"), run("key-two", "run_two", "cancelled")},
		Peaks:   Peaks{Lanes: 1, Slots: 1, ProfilePlaces: map[string]int{"model@1": 1}},
		Cleanup: Cleanup{Observed: true},
	}
}

func TestReportRoundTripPreservesUnknownSignals(t *testing.T) {
	report := sampleReport()
	var buf bytes.Buffer
	if err := Write(&buf, report); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"eligible", "claimed", "reserved", "active", "released"} {
		if !bytes.Contains(buf.Bytes(), []byte(`"`+field+`":null`)) {
			t.Fatalf("unobserved %s signal must be explicit null", field)
		}
	}
	decoded, err := Read(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded.Runs) != 2 || decoded.Runs[0].Active != nil || decoded.Runs[1].Outcome != "cancelled" {
		t.Fatalf("unexpected decoded sample: %+v", decoded.Runs)
	}
}

func TestReportRejectsDamagedSamples(t *testing.T) {
	cases := []struct {
		name, diagnostic string
		damage           func(*Report)
	}{
		{"unavailable database", "database unavailable", func(r *Report) { r.DatabaseAvailable = false }},
		{"empty sample", "empty run sample", func(r *Report) { r.Runs = nil }},
		{"short sample", "sample does not reconcile", func(r *Report) { r.Runs = r.Runs[:1] }},
		{"over-limit sample", "sample does not reconcile", func(r *Report) { r.Limits.ExpectedRuns = MaxRuns + 1 }},
		{"duplicate key", "duplicates", func(r *Report) { r.Runs[1].Key = r.Runs[0].Key }},
		{"duplicate Run ID", "duplicates", func(r *Report) { r.Runs[1].ID = r.Runs[0].ID }},
		{"missing accepted", "missing submitted or accepted", func(r *Report) { r.Runs[0].Accepted = nil }},
		{"missing terminal", "missing terminal", func(r *Report) { r.Runs[0].Terminal = nil }},
		{"nonterminal outcome", "invalid terminal outcome", func(r *Report) { r.Runs[0].Outcome = "running" }},
		{"unknown cleanup", "cleanup counts were not observed", func(r *Report) { r.Cleanup.Observed = false }},
		{"queue did not drain", "did not drain", func(r *Report) { r.Cleanup.Queued = 1 }},
		{"leaked reservation", "did not drain", func(r *Report) { r.Cleanup.Reservations = 1 }},
		{"leaked allocation", "did not drain", func(r *Report) { r.Cleanup.Allocations = 1 }},
		{"lane overage", "lane or slot peak", func(r *Report) { r.Peaks.Lanes = 3 }},
		{"slot overage", "lane or slot peak", func(r *Report) { r.Peaks.Slots = 5 }},
		{"slots cannot fit lanes", "cannot fit", func(r *Report) { r.Peaks.Slots = 2 }},
		{"profile overage", "excessive observed places", func(r *Report) { r.Peaks.ProfilePlaces["model@1"]++ }},
		{"foreign profile", "missing or excessive", func(r *Report) {
			delete(r.Peaks.ProfilePlaces, "model@1")
			r.Peaks.ProfilePlaces["other@1"] = 1
		}},
		{"unredacted URL", "malformed report provenance", func(r *Report) { r.Backend = "postgres://user:secret@host/db" }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			report := sampleReport()
			c.damage(&report)
			var buf bytes.Buffer
			err := Write(&buf, report)
			if err == nil || !strings.Contains(err.Error(), c.diagnostic) || buf.Len() != 0 {
				t.Fatalf("expected rejection containing %q without output, got %v and %d bytes", c.diagnostic, err, buf.Len())
			}
		})
	}
}

func TestReadRejectsExtraFieldsDocumentsAndSize(t *testing.T) {
	var buf bytes.Buffer
	if err := Write(&buf, sampleReport()); err != nil {
		t.Fatal(err)
	}
	for _, body := range []string{
		`{"processEnvironment":"not part of the schema",` + buf.String()[1:],
		buf.String() + `{}`,
		strings.Repeat(" ", MaxReportBytes+1),
	} {
		if _, err := Read(strings.NewReader(body)); err == nil {
			t.Fatal("damaged report parsed successfully")
		}
	}
}

func TestZeroSlotStageCannotConsumeSlots(t *testing.T) {
	report := sampleReport()
	report.Limits.SlotsPerStage = 0
	report.Limits.ProfileIDs = nil
	report.Limits.ProfileLimits = nil
	report.Peaks = Peaks{}
	if err := Validate(report); err != nil {
		t.Fatal(err)
	}
	report.Peaks.Slots = 1
	if err := Validate(report); err == nil {
		t.Fatal("unexpected slot consumption was accepted")
	}
}
