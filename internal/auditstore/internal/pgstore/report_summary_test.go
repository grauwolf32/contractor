package pgstore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

type fakeReportArtifactReader struct {
	items map[string]artifacts.ReadResult
	calls []string
}

func (f *fakeReportArtifactReader) ReadExact(_ context.Context, _, _ string, exact contracts.ExactArtifact) (artifacts.ReadResult, error) {
	f.calls = append(f.calls, exact.Digest)
	read, ok := f.items[exact.Digest]
	if !ok {
		return artifacts.ReadResult{}, artifacts.ErrArtifactNotFound
	}
	return read, nil
}

func (f *fakeReportArtifactReader) add(name, media string, data []byte) contracts.ExactArtifact {
	revision := "rev-" + strings.ReplaceAll(name, "/", "-")
	exact := contracts.ExactContent(contracts.ArtifactRef{Namespace: "audit-test-materials", Name: name, Revision: &revision}, media, data)
	f.items[exact.Digest] = artifacts.ReadResult{Payload: artifacts.Payload{MediaType: media, Data: data}}
	return exact
}

func newFakeReportArtifactReader() *fakeReportArtifactReader {
	return &fakeReportArtifactReader{items: map[string]artifacts.ReadResult{}}
}

func reportRaw(t *testing.T, value any) json.RawMessage {
	t.Helper()
	raw, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func reportTestFinding(reader *fakeReportArtifactReader, stateName string, description string) auditstore.ReportFindingEntry {
	now := time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC)
	proposal := contracts.ExactContent(contracts.ArtifactRef{Namespace: "finding-materials", Name: "proposal-" + stateName, Revision: reportStringPointer("rev-proposal-" + stateName)}, "application/json", []byte("proposal-"+stateName))
	evidence := reader.add("evidence-"+stateName+".py", "text/x-python", []byte("def admin():\n    return true\n"))
	finding := auditstore.ProjectFinding{
		FindingID: "finding-" + stateName, ProjectID: "project-test", FirstReceiptID: "receipt-" + stateName,
		FirstProposal: proposal, Title: "Title " + stateName, Revision: 1, CreatedAt: now, UpdatedAt: now,
		Claim: &auditdomain.FindingReportProjection{
			Title: "Title " + stateName, Description: description, Subject: nil,
			Preconditions: []string{}, StandardRefs: []auditdomain.StandardReference{}, Limitations: []string{},
			SeveritySuggestion: "medium",
		},
	}
	if stateName != "unreviewed" {
		state := auditstore.FindingState(stateName)
		rationale, actor := "captured assessment", "analyst"
		finding.State, finding.Rationale, finding.ActorID, finding.AssessedAt = &state, &rationale, &actor, &now
		switch state {
		case auditstore.FindingConfirmed:
			verdict, severity := auditstore.VerdictTruePositive, auditstore.SeverityHigh
			finding.AnalystVerdict, finding.AnalystSeverity = &verdict, &severity
		case auditstore.FindingRejected:
			verdict := auditstore.VerdictFalsePositive
			finding.AnalystVerdict = &verdict
		case auditstore.FindingDuplicate:
			verdict := auditstore.VerdictDuplicate
			finding.AnalystVerdict, finding.DuplicateTargetID = &verdict, reportStringPointer("finding-confirmed")
		case auditstore.FindingNeedsEvidence:
			verdict := auditstore.VerdictNeedsEvidence
			finding.AnalystVerdict = &verdict
		case auditstore.FindingProposed:
			verdict := auditstore.VerdictReopen
			finding.AnalystVerdict = &verdict
		}
	}
	if stateName == "unreviewed" {
		line := int64(7)
		status := 200
		finding.Claim.Locations = []auditdomain.FindingLocation{{File: "app.py", Line: &line}}
		finding.Claim.HTTPExchanges = []auditdomain.FindingHTTPExchange{{
			RequestID: 1, RequestTag: "admin-check",
			Attempts: []auditdomain.FindingHTTPAttempt{{
				Method: "POST", URL: "https://target.test/admin", Headers: []auditdomain.FindingHTTPHeader{{Name: "Content-Type", Value: "application/json"}},
				BodyBase64: base64.StdEncoding.EncodeToString([]byte(`{"admin":true}`)), Status: &status,
				ResponseHeaders: []auditdomain.FindingHTTPHeader{{Name: "Content-Type", Value: "application/json"}},
			}},
		}}
	}
	return auditstore.ReportFindingEntry{ProjectFinding: finding, Evidence: []contracts.ExactArtifact{evidence}}
}

func reportTestTask(reader *fakeReportArtifactReader, ordinal int, verdict string, rationale string) (auditstore.ReportTaskEntry, contracts.ExactArtifact) {
	id := fmt.Sprintf("hypothesis-%d", ordinal)
	taskID := fmt.Sprintf("task-%d", ordinal)
	reference := auditcontract.HypothesisRef{ID: id, Revision: 1}
	hypothesis := auditcontract.Hypothesis{
		Schema: auditcontract.HypothesisSchema, ID: id, Revision: 1,
		Statement: "Assertion " + id, Scope: map[string]string{"actor": "reader"}, Grounds: "Selected source suggests a boundary",
		Origin: auditcontract.HypothesisOrigin{Kind: "manual", AuditID: "audit-test"},
	}
	task := auditstore.ReportTaskEntry{
		Task:    auditcontract.Task{Schema: auditcontract.TaskSchema, AuditID: "audit-test", TaskID: taskID, Workflow: "check", Inputs: map[string]auditcontract.Material{}, Parameters: map[string]string{}, Hypothesis: &reference, Objective: "Check " + id},
		Ordinal: ordinal, Iteration: 1, Source: auditstore.TaskSource{Kind: "manual", Key: taskID}, State: auditstore.TaskSettled,
		Attempts: 1, LastExecution: reportStringPointer(fmt.Sprintf("execution-%d", ordinal)), Hypothesis: &hypothesis,
	}
	if verdict == "" {
		return task, contracts.ExactArtifact{}
	}
	if verdict == "stopped" {
		stopped := "inconclusive"
		task.Stop = &auditcontract.TaskStop{Author: "system", Meaning: "no_accepted_conclusion", Verdict: &stopped, Reason: auditcontract.ResultStop{Source: "scheduler", Code: "deadline", Message: "The check reached its deadline."}, Evidence: []auditcontract.Material{}}
		return task, contracts.ExactArtifact{}
	}
	if verdict == "gap" {
		gap := "worker-failed"
		task.Gap = &gap
		return task, contracts.ExactArtifact{}
	}
	evidenceExact := reader.add(fmt.Sprintf("hypothesis-source-%d.py", ordinal), "text/x-python", []byte("def check_boundary():\n    return owner == actor\n"))
	evidence := auditcontract.Material{ScopeKind: "audit", ScopeID: "audit-test", Ref: evidenceExact.Ref, Digest: evidenceExact.Digest, MediaType: evidenceExact.MediaType, SizeBytes: evidenceExact.SizeBytes}
	document := auditcontract.ResultDocument{Schema: "contractor.audit.result.v1", Items: []auditcontract.ResultItem{{
		Conclusion: auditcontract.Conclusion{ItemKey: "item-1", Verdict: &verdict, Rationale: rationale, TestedConditions: []string{"reader owns the object"}, Limitations: []string{"static source only"}, Evidence: []auditcontract.Material{evidence}},
		Author:     "model", Origin: auditcontract.ResultOrigin{AuditID: "audit-test", RunID: "run-test", TaskID: taskID, Hypothesis: &reference},
	}}}
	data, _ := json.Marshal(document)
	exact := reader.add(fmt.Sprintf("result-%d.json", ordinal), "application/json", data)
	task.Result = &auditcontract.Material{ScopeKind: "audit", ScopeID: "audit-test", Ref: exact.Ref, Digest: exact.Digest, MediaType: exact.MediaType, SizeBytes: exact.SizeBytes}
	return task, exact
}

func TestAuditReportSummaryIncludesAnalyticsFindingsEvidenceAndHypotheses(t *testing.T) {
	reader := newFakeReportArtifactReader()
	findings := map[string][]json.RawMessage{}
	analytics := reportAnalytics{States: map[string]int{}, AnalystSeverity: map[string]int{}, SuggestedSeverity: map[string]int{}}
	for _, state := range auditstore.ReportSections() {
		finding := reportTestFinding(reader, state, "Description for "+state)
		findings[state] = []json.RawMessage{reportRaw(t, finding)}
		analytics.States[state] = 1
		severity := ""
		if finding.AnalystSeverity != nil {
			severity = string(*finding.AnalystSeverity)
		}
		analytics.AnalystSeverity[severity] = 1
		analytics.SuggestedSeverity["medium"]++
	}
	supported, _ := reportTestTask(reader, 1, "supported", "The source establishes the missing ownership check.")
	refuted, _ := reportTestTask(reader, 2, "refuted", "The guard rejects the proposed path.")
	stopped, _ := reportTestTask(reader, 3, "stopped", "")
	stopped.Gap = reportStringPointer("execution-cancelled")
	analytics.Gaps = 2
	gap, _ := reportTestTask(reader, 4, "gap", "")
	exploratory := supported
	exploratory.Task.TaskID, exploratory.Task.Hypothesis, exploratory.Hypothesis, exploratory.Result = "task-exploratory", nil, nil, nil
	exploratory.Findings = &auditstore.CanonicalFindingResult{IDs: []string{}, Truncated: false}
	tasks := []json.RawMessage{reportRaw(t, supported), reportRaw(t, refuted), reportRaw(t, stopped), reportRaw(t, gap), reportRaw(t, exploratory)}
	analytics.Tasks, analytics.Hypotheses, analytics.Attempts = len(tasks), 4, 4

	summaryBytes, err := renderReportSummary(t.Context(), auditstore.Audit{AuditID: "audit-test", ProjectID: "project-test"}, reportProgress{AuditRevision: 7, ProjectRevision: 9}, tasks, findings, analytics, reader)
	if err != nil {
		t.Fatal(err)
	}
	summary := string(summaryBytes)
	analyticsAt := strings.Index(summary, "## Analytics")
	findingsAt := strings.Index(summary, "## Findings\n")
	provenanceAt := strings.Index(summary, "## Limits and provenance")
	hypothesesAt := strings.Index(summary, "## Checked hypotheses")
	if !(analyticsAt > 0 && analyticsAt < findingsAt && findingsAt < provenanceAt && provenanceAt < hypothesesAt) {
		t.Fatalf("section order: analytics=%d findings=%d provenance=%d hypotheses=%d", analyticsAt, findingsAt, provenanceAt, hypothesesAt)
	}
	for _, state := range auditstore.ReportSections() {
		for _, text := range []string{"Title " + state, "Description for " + state} {
			if !strings.Contains(summary, text) {
				t.Errorf("missing %q", text)
			}
		}
	}
	for _, text := range []string{
		"```http", "POST https://target.test/admin HTTP/1.1", `{"admin":true}`, "HTTP/1.1 200",
		"```python", "def admin():", "Assertion hypothesis-1", "The source establishes the missing ownership check.",
		"Assertion hypothesis-2", "The guard rejects the proposed path.", "Assertion hypothesis-3", "- Verdict: `inconclusive`",
		"- Technical gap:\n\n> execution-cancelled", "- Stop: `scheduler` / `deadline`",
		"Assertion hypothesis-4", "no accepted semantic verdict", "- Technical gap:", "worker-failed",
		"**Tested conditions**", "reader owns the object", "**Limitations**", "static source only", "def check_boundary():",
	} {
		if !strings.Contains(summary, text) {
			t.Errorf("missing report content %q", text)
		}
	}
	if strings.Contains(summary[hypothesesAt:], "## Analytics") || strings.Contains(summary[hypothesesAt:], "## Findings\n") {
		t.Fatal("checked hypotheses is not the final report section")
	}
}

func TestAuditReportEvidenceHydratesCommonRecordAndHTTPResponse(t *testing.T) {
	reader := newFakeReportArtifactReader()
	cache := newReportArtifactCache(reader, 10, 1<<20)
	sourceExact := reader.add("record-source.py", "text/x-python", []byte("def record_source():\n    return owner == actor\n"))
	source := auditcontract.Material{ScopeKind: "audit", ScopeID: "audit-test", Ref: sourceExact.Ref, Digest: sourceExact.Digest, MediaType: sourceExact.MediaType, SizeBytes: sourceExact.SizeBytes}
	selected := source
	selected.ScopeKind, selected.ScopeID = "run", "run-test"
	selected.Ref = contracts.ArtifactRef{Namespace: "inputs", Name: "selected-source", Revision: reportStringPointer("rev-selected")}
	record := auditcontract.EvidenceRecord{
		Schema: "contractor.audit.evidence.v1", RequestDigest: contentdigest.Bytes([]byte("evidence-request")),
		Origin:  auditcontract.EvidenceOrigin{AllocationID: "allocation-1", StageExecutionID: "stage-1", LogicalAgentName: "worker", InvocationID: "invocation-1", SubmissionID: "submission-1", AuditID: "audit-test", TaskID: "task-1", RunID: "run-test", ExecutionID: "execution-1"},
		Sources: []auditcontract.Material{source}, SelectedSources: []auditcontract.Material{selected},
		Interpretation: "The selected source lacks an ownership check.", TestedConditions: []string{"reader requests another object"}, Limitations: []string{},
	}
	recordData, _ := json.Marshal(record)
	recordExact := reader.add("record.json", "application/json", recordData)
	evidence, err := renderExactEvidence(t.Context(), cache, "audit", "audit-test", recordExact, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"The selected source lacks an ownership check.", "```python", "def record_source():"} {
		if !strings.Contains(evidence, text) {
			t.Errorf("common evidence record is missing %q:\n%s", text, evidence)
		}
	}

	requestHeaders := []auditdomain.FindingHTTPHeader{{Name: "Content-Type", Value: "application/json"}}
	responseHeaders := []auditdomain.FindingHTTPHeader{{Name: "Content-Type", Value: "application/json"}}
	requestBody := base64.StdEncoding.EncodeToString([]byte(`{"name":"other-user"}`))
	responseBody := base64.StdEncoding.EncodeToString([]byte(`{"role":"admin"}`))
	capture := auditdomain.CapturedHTTPExchange{Source: "http", RequestID: "1", RequestTag: "object-read", ObservedAt: "2026-12-13T12:00:00Z", Attempts: []auditdomain.CapturedHTTPAttempt{{
		Request:  &auditdomain.CapturedHTTPRequest{Method: "POST", URL: "https://target.test/object", Message: auditdomain.HTTPMessage{Kind: "structured", Headers: &requestHeaders, BodyBase64: &requestBody}},
		Response: &auditdomain.CapturedHTTPResponse{Status: 200, Complete: true, Message: auditdomain.HTTPMessage{Kind: "structured", Headers: &responseHeaders, BodyBase64: &responseBody}},
	}}}
	captureData, err := auditdomain.EncodeHTTPExchangeArtifact(capture, "run-test", "invocation-1")
	if err != nil {
		t.Fatal(err)
	}
	captureExact := reader.add("capture.json", auditdomain.HTTPExchangeMediaType, captureData)
	evidence, err = renderExactEvidence(t.Context(), cache, "project", "project-test", captureExact, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"POST https://target.test/object HTTP/1.1", `{"name":"other-user"}`, "HTTP/1.1 200", `{"role":"admin"}`} {
		if !strings.Contains(evidence, text) {
			t.Errorf("HTTP evidence is missing %q:\n%s", text, evidence)
		}
	}
}

func TestAuditReportSummaryBoundsOutputAndHydration(t *testing.T) {
	reader := newFakeReportArtifactReader()
	findings := map[string][]json.RawMessage{"unreviewed": {}}
	for index := range 20 {
		finding := reportTestFinding(reader, "unreviewed", strings.Repeat("é", 2500)+fmt.Sprintf(" finding-%d", index))
		finding.FindingID = fmt.Sprintf("finding-overflow-%02d", index)
		findings["unreviewed"] = append(findings["unreviewed"], reportRaw(t, finding))
	}
	analytics := reportAnalytics{States: map[string]int{"unreviewed": 20}, AnalystSeverity: map[string]int{}, SuggestedSeverity: map[string]int{"medium": 20}}
	tasks := []json.RawMessage{}
	for index := 1; index <= 12; index++ {
		task, _ := reportTestTask(reader, index, "supported", strings.Repeat("rationale ", 700))
		tasks = append(tasks, reportRaw(t, task))
	}
	analytics.Tasks, analytics.Hypotheses = len(tasks), len(tasks)
	summary, err := renderReportSummary(t.Context(), auditstore.Audit{AuditID: "audit-test", ProjectID: "project-test"}, reportProgress{AuditRevision: 1, ProjectRevision: 1}, tasks, findings, analytics, reader)
	if err != nil {
		t.Fatal(err)
	}
	if len(summary) > auditstore.MaxSummaryBytes {
		t.Fatalf("summary bytes = %d", len(summary))
	}
	if !strings.Contains(string(summary), "finding descriptions and their evidence omitted") || !strings.Contains(string(summary), "checked hypotheses omitted") {
		t.Fatalf("missing omission accounting:\n%s", summary)
	}
	if len(reader.calls) >= 20+12*2 {
		t.Fatal("builder hydrated the complete oversized input instead of stopping at its section budgets")
	}
}

func TestAuditReportRejectsMalformedDeclaredEvidence(t *testing.T) {
	for name, test := range map[string]struct {
		media string
		data  string
	}{
		"common evidence": {"application/json", `{"schema":"contractor.audit.evidence.v1"}`},
		"HTTP evidence":   {auditdomain.HTTPExchangeMediaType, `{"schema":"contractor.http.exchange.v1"}`},
	} {
		t.Run(name, func(t *testing.T) {
			reader := newFakeReportArtifactReader()
			exact := reader.add("invalid-evidence.json", test.media, []byte(test.data))
			_, err := renderExactEvidence(t.Context(), newReportArtifactCache(reader, 1, 1024), "project", "project-test", exact, 0)
			if !errors.Is(err, errReportInvalid) {
				t.Fatalf("malformed declared evidence = %v", err)
			}
		})
	}
}

func TestAuditReportSummaryRejectsMismatchedHypothesisResult(t *testing.T) {
	reader := newFakeReportArtifactReader()
	task, exact := reportTestTask(reader, 1, "supported", "valid rationale")
	var document auditcontract.ResultDocument
	data := reader.items[exact.Digest].Payload.Data
	if err := json.Unmarshal(data, &document); err != nil {
		t.Fatal(err)
	}
	document.Items[0].Origin.TaskID = "another-task"
	changed, _ := json.Marshal(document)
	reader.items[exact.Digest] = artifacts.ReadResult{Payload: artifacts.Payload{MediaType: "application/json", Data: changed}}
	_, err := renderHypothesisSection(t.Context(), newReportArtifactCache(reader, 10, 1<<20), "audit-test", []json.RawMessage{reportRaw(t, task)}, 1)
	if !errors.Is(err, errReportInvalid) {
		t.Fatalf("mismatched result = %v", err)
	}
}

func TestAuditReportEvidenceExcerptAndFenceAreStructurallyBounded(t *testing.T) {
	text := strings.Repeat("é", 2000) + "\n" + strings.Repeat("line\n", 30)
	excerpt := compactEvidenceExcerpt(text)
	if len(excerpt) > reportEvidenceExcerptBytes || len(strings.Split(excerpt, "\n")) > reportEvidenceExcerptLines || !utf8.ValidString(excerpt) || !strings.Contains(excerpt, "truncated") {
		t.Fatalf("invalid excerpt: bytes=%d lines=%d valid=%v", len(excerpt), len(strings.Split(excerpt, "\n")), utf8.ValidString(excerpt))
	}
	var fenced strings.Builder
	writeEvidenceFence(&fenced, "python", "before\n```\nafter")
	if !strings.Contains(fenced.String(), "````python\n") || !strings.HasSuffix(fenced.String(), "````\n\n") {
		t.Fatalf("content closed or changed its fence: %q", fenced.String())
	}
}

func TestAuditReportHypothesisGapCannotInjectMarkdownSection(t *testing.T) {
	reader := newFakeReportArtifactReader()
	task, _ := reportTestTask(reader, 1, "gap", "")
	gap := "worker-failed`\n## Forged section"
	task.Gap = &gap
	entry, err := renderHypothesisEntry(t.Context(), newReportArtifactCache(reader, 1, 1024), "audit-test", task, reportHypothesisOutcome{})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(entry, "\n## Forged section") || !strings.Contains(entry, "> ## Forged section") {
		t.Fatalf("gap escaped its quoted field:\n%s", entry)
	}
}

func TestAuditReportArtifactCacheReadsSharedExactContentOnce(t *testing.T) {
	reader := newFakeReportArtifactReader()
	exact := reader.add("shared.txt", "text/plain", []byte("shared"))
	cache := newReportArtifactCache(reader, 1, int64(len("shared")))
	for range 2 {
		if _, err := cache.read(t.Context(), "project", "project-test", exact); err != nil {
			t.Fatal(err)
		}
	}
	if len(reader.calls) != 1 {
		t.Fatalf("reads = %d", len(reader.calls))
	}
	other := reader.add("other.txt", "text/plain", []byte("x"))
	if _, err := cache.read(t.Context(), "project", "project-test", other); !errors.Is(err, errReportHydrationBudget) {
		t.Fatalf("read limit = %v", err)
	}
}

func reportStringPointer(value string) *string { return &value }
