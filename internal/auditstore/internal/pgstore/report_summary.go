package pgstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	reportFindingMarkdownBytes    = 40 << 10
	reportHypothesisMarkdownBytes = 16 << 10
	reportSectionArtifactReads    = 100
	reportSectionArtifactBytes    = int64(4 << 20)
)

type reportAnalytics struct {
	Tasks             int
	Gaps              int
	Attempts          int
	Hypotheses        int
	States            map[string]int
	AnalystSeverity   map[string]int
	SuggestedSeverity map[string]int
}

type reportExactReader interface {
	ReadExact(context.Context, string, string, auditstore.ExactArtifact) (artifacts.ReadResult, error)
}

type reportServiceReader struct {
	service   *artifacts.Service
	projectID string
	auditID   string
}

func (r reportServiceReader) ReadExact(ctx context.Context, scopeKind, scopeID string, exact auditstore.ExactArtifact) (artifacts.ReadResult, error) {
	if scopeKind == "project" && scopeID != r.projectID || scopeKind == "audit" && scopeID != r.auditID {
		return artifacts.ReadResult{}, errReportInvalid
	}
	var scope artifacts.Scope
	var err error
	switch scopeKind {
	case "project":
		scope, err = artifacts.ProjectScope(scopeID)
	case "audit":
		scope, err = artifacts.AuditScope(scopeID)
	default:
		return artifacts.ReadResult{}, errReportInvalid
	}
	if err != nil {
		return artifacts.ReadResult{}, err
	}
	store, err := r.service.Scoped(scope)
	if err != nil {
		return artifacts.ReadResult{}, err
	}
	return store.ReadExact(ctx, exact)
}

func renderReportSummary(
	ctx context.Context,
	audit auditstore.Audit,
	progress reportProgress,
	tasks []json.RawMessage,
	findings map[string][]json.RawMessage,
	analytics reportAnalytics,
	store reportExactReader,
) ([]byte, error) {
	var summary strings.Builder
	fmt.Fprintf(&summary, "# Audit report\n\nAudit `%s` in Project `%s`.\n\n", audit.AuditID, audit.ProjectID)
	writeReportAnalytics(&summary, analytics)

	findingCache := newReportArtifactCache(store, reportSectionArtifactReads, reportSectionArtifactBytes)
	findingSection, err := renderFindingSection(ctx, findingCache, findings, analytics.States)
	if err != nil {
		return nil, err
	}
	summary.WriteString(findingSection)

	fmt.Fprintf(&summary, "## Limits and provenance\n\nThis report captures Audit revision %d and Project Finding revision %d. The JSON report contains the pinned baseline, limits, Task result references, attempt provenance, Finding projections and exact evidence descriptors. Fenced evidence is a compact excerpt; explicit omission and truncation markers point to the exact retained Artifacts and report.json. Technical completion is not a security verdict or a compliance claim. Unresolved evidence and later owner edits do not change these exact bytes.\n\n", progress.AuditRevision, progress.ProjectRevision)

	hypothesisCache := newReportArtifactCache(store, reportSectionArtifactReads, reportSectionArtifactBytes)
	hypothesisSection, err := renderHypothesisSection(ctx, hypothesisCache, audit.AuditID, tasks, analytics.Hypotheses)
	if err != nil {
		return nil, err
	}
	summary.WriteString(hypothesisSection)
	if summary.Len() > auditstore.MaxSummaryBytes {
		return nil, errReportInvalid
	}
	return []byte(summary.String()), nil
}

func writeReportAnalytics(summary *strings.Builder, analytics reportAnalytics) {
	findings := 0
	for _, count := range analytics.States {
		findings += count
	}
	summary.WriteString("## Analytics\n\n### Work\n\n| Measure | Count |\n| --- | ---: |\n")
	fmt.Fprintf(summary, "| Settled Tasks | %d |\n", analytics.Tasks)
	fmt.Fprintf(summary, "| Tasks with a technical gap | %d |\n", analytics.Gaps)
	fmt.Fprintf(summary, "| Attempts | %d |\n", analytics.Attempts)
	fmt.Fprintf(summary, "| Findings | %d |\n", findings)
	fmt.Fprintf(summary, "| Checked hypotheses | %d |\n\n", analytics.Hypotheses)

	summary.WriteString("### Findings by assessment\n\n| Assessment | Count |\n| --- | ---: |\n")
	for _, state := range auditstore.ReportSections() {
		fmt.Fprintf(summary, "| %s | %d |\n", reportStateLabel(state), analytics.States[state])
	}
	summary.WriteString("\n### Findings by severity\n\nAnalyst severity and producer suggestions remain separate.\n\n| Severity | Analyst | Suggested |\n| --- | ---: | ---: |\n")
	for _, severity := range []string{"critical", "high", "medium", "low", "informational", ""} {
		label := severity
		if label == "" {
			label = "Not rated / not suggested"
		}
		fmt.Fprintf(summary, "| %s | %d | %d |\n", label, analytics.AnalystSeverity[severity], analytics.SuggestedSeverity[severity])
	}
	summary.WriteString("\n")
}

func renderFindingSection(
	ctx context.Context,
	cache *reportArtifactCache,
	findings map[string][]json.RawMessage,
	counts map[string]int,
) (string, error) {
	var section strings.Builder
	section.WriteString("## Findings\n\n")
	total := 0
	for _, count := range counts {
		total += count
	}
	if total == 0 {
		section.WriteString("None.\n\n")
		return section.String(), nil
	}
	rendered := 0
	stopped := false
	for _, state := range auditstore.ReportSections() {
		for _, raw := range findings[state] {
			var finding auditstore.ReportFindingEntry
			if strictjson.Decode(raw, &finding) != nil || finding.Validate() != nil || finding.Claim == nil {
				return "", errReportInvalid
			}
			entry, err := renderFindingEntry(ctx, cache, finding, state)
			if err != nil {
				return "", err
			}
			if section.Len()+len(entry)+len(findingOmission(total-rendered-1)) > reportFindingMarkdownBytes {
				stopped = true
				break
			}
			section.WriteString(entry)
			rendered++
		}
		if stopped {
			break
		}
	}
	if rendered < total {
		section.WriteString(findingOmission(total - rendered))
	}
	return section.String(), nil
}

func findingOmission(count int) string {
	if count == 0 {
		return ""
	}
	return fmt.Sprintf("… %d finding descriptions and their evidence omitted by the Markdown size budget; see report.json.\n\n", count)
}

func renderFindingEntry(ctx context.Context, cache *reportArtifactCache, finding auditstore.ReportFindingEntry, state string) (string, error) {
	var entry strings.Builder
	fmt.Fprintf(&entry, "### Finding `%s`\n\n", finding.FindingID)
	fmt.Fprintf(&entry, "- Assessment: `%s`\n", reportStateLabel(state))
	if finding.AnalystSeverity != nil {
		fmt.Fprintf(&entry, "- Analyst severity: `%s`\n", *finding.AnalystSeverity)
	} else {
		entry.WriteString("- Analyst severity: not rated\n")
	}
	if finding.Claim.SeveritySuggestion == "" {
		entry.WriteString("- Suggested severity: not suggested\n")
	} else {
		fmt.Fprintf(&entry, "- Suggested severity: `%s`\n", finding.Claim.SeveritySuggestion)
	}
	entry.WriteString("\n**Title**\n\n")
	writeMarkdownQuote(&entry, finding.Claim.Title)
	entry.WriteString("\n**Description**\n\n")
	writeMarkdownQuote(&entry, finding.Claim.Description)
	entry.WriteString("\n**Evidence**\n\n")
	evidence, err := renderFindingEvidence(ctx, cache, finding)
	if err != nil {
		return "", err
	}
	entry.WriteString(evidence)
	return entry.String(), nil
}

type reportHypothesisOutcome struct {
	Verdict          string
	Rationale        string
	TestedConditions []string
	Limitations      []string
	Evidence         []auditcontract.Material
	Stop             *auditcontract.TaskStop
	Gap              *string
}

func renderHypothesisSection(
	ctx context.Context,
	cache *reportArtifactCache,
	auditID string,
	tasks []json.RawMessage,
	total int,
) (string, error) {
	var section strings.Builder
	section.WriteString("## Checked hypotheses\n\n")
	if total == 0 {
		section.WriteString("None.\n")
		return section.String(), nil
	}
	rendered := 0
	stopped := false
	for _, raw := range tasks {
		var task auditstore.ReportTaskEntry
		if strictjson.Decode(raw, &task) != nil || task.Task.AuditID != auditID || task.State != auditstore.TaskSettled {
			return "", errReportInvalid
		}
		if task.Hypothesis == nil {
			continue
		}
		outcome, err := readHypothesisOutcome(ctx, cache, task)
		if errors.Is(err, errReportHydrationBudget) {
			stopped = true
			break
		}
		if err != nil {
			return "", err
		}
		entry, err := renderHypothesisEntry(ctx, cache, auditID, task, outcome)
		if err != nil {
			return "", err
		}
		if section.Len()+len(entry)+len(hypothesisOmission(total-rendered-1)) > reportHypothesisMarkdownBytes {
			stopped = true
			break
		}
		section.WriteString(entry)
		rendered++
	}
	if stopped || rendered < total {
		section.WriteString(hypothesisOmission(total - rendered))
	}
	return section.String(), nil
}

func hypothesisOmission(count int) string {
	if count <= 0 {
		return ""
	}
	return fmt.Sprintf("… %d checked hypotheses omitted by the Markdown size or exact-result read budget; see report.json.\n", count)
}

func readHypothesisOutcome(ctx context.Context, cache *reportArtifactCache, task auditstore.ReportTaskEntry) (reportHypothesisOutcome, error) {
	if task.Result == nil {
		if task.Stop != nil {
			if task.Stop.Verdict == nil {
				return reportHypothesisOutcome{}, errReportInvalid
			}
			return reportHypothesisOutcome{Verdict: *task.Stop.Verdict, Rationale: task.Stop.Reason.Message, Stop: task.Stop, Evidence: task.Stop.Evidence}, nil
		}
		return reportHypothesisOutcome{Gap: task.Gap}, nil
	}
	if task.Result.ScopeKind != "audit" || task.Result.ScopeID != task.Task.AuditID {
		return reportHypothesisOutcome{}, errReportInvalid
	}
	read, err := cache.read(ctx, task.Result.ScopeKind, task.Result.ScopeID, task.Result.Exact())
	if err != nil {
		return reportHypothesisOutcome{}, err
	}
	if read.Payload.MediaType != "application/json" || auditcontract.ValidateResultShape("contractor.audit.result.v1", read.Payload.Data) != nil {
		return reportHypothesisOutcome{}, errReportInvalid
	}
	var document auditcontract.ResultDocument
	if strictjson.Decode(read.Payload.Data, &document) != nil {
		return reportHypothesisOutcome{}, errReportInvalid
	}
	matches := []auditcontract.ResultItem{}
	for _, item := range document.Items {
		if item.Origin.AuditID == task.Task.AuditID && item.Origin.TaskID == task.Task.TaskID &&
			item.Origin.Hypothesis != nil && task.Task.Hypothesis != nil && *item.Origin.Hypothesis == *task.Task.Hypothesis {
			matches = append(matches, item)
		}
	}
	if len(matches) != 1 || matches[0].Verdict == nil {
		return reportHypothesisOutcome{}, errReportInvalid
	}
	item := matches[0]
	return reportHypothesisOutcome{
		Verdict: *item.Verdict, Rationale: item.Rationale,
		TestedConditions: item.TestedConditions, Limitations: item.Limitations, Evidence: item.Evidence,
	}, nil
}

func renderHypothesisEntry(
	ctx context.Context,
	cache *reportArtifactCache,
	auditID string,
	task auditstore.ReportTaskEntry,
	outcome reportHypothesisOutcome,
) (string, error) {
	var entry strings.Builder
	fmt.Fprintf(&entry, "### Hypothesis `%s` revision %d\n\n", task.Hypothesis.ID, task.Hypothesis.Revision)
	fmt.Fprintf(&entry, "- Task: `%s`\n", task.Task.TaskID)
	if outcome.Verdict == "" {
		entry.WriteString("- Verdict: no accepted semantic verdict\n")
	} else {
		fmt.Fprintf(&entry, "- Verdict: `%s`\n", outcome.Verdict)
	}
	if outcome.Gap != nil {
		entry.WriteString("- Technical gap:\n\n")
		writeMarkdownQuote(&entry, *outcome.Gap)
	}
	if outcome.Stop != nil {
		fmt.Fprintf(&entry, "- Stop: `%s` / `%s`\n", outcome.Stop.Reason.Source, outcome.Stop.Reason.Code)
	}
	entry.WriteString("\n**Statement**\n\n")
	writeMarkdownQuote(&entry, task.Hypothesis.Statement)
	if task.Hypothesis.Grounds != "" {
		entry.WriteString("\n**Grounds**\n\n")
		writeMarkdownQuote(&entry, task.Hypothesis.Grounds)
	}
	if outcome.Rationale != "" {
		entry.WriteString("\n**Rationale**\n\n")
		writeMarkdownQuote(&entry, outcome.Rationale)
	}
	writeReportStringList(&entry, "Tested conditions", outcome.TestedConditions)
	writeReportStringList(&entry, "Limitations", outcome.Limitations)
	if len(outcome.Evidence) > 0 {
		entry.WriteString("\n**Evidence**\n\n")
		for _, material := range outcome.Evidence {
			if material.ScopeKind != "audit" || material.ScopeID != auditID || material.Validate() != nil {
				return "", errReportInvalid
			}
			evidence, err := renderExactEvidence(ctx, cache, material.ScopeKind, material.ScopeID, material.Exact(), 0)
			if errors.Is(err, errReportHydrationBudget) {
				writeMarkdownQuote(&entry, "Exact evidence not hydrated after the section read budget; see report.json.")
				break
			}
			if err != nil {
				return "", err
			}
			entry.WriteString(evidence)
		}
	}
	entry.WriteString("\n")
	return entry.String(), nil
}

func writeReportStringList(builder *strings.Builder, label string, values []string) {
	if len(values) == 0 {
		return
	}
	fmt.Fprintf(builder, "\n**%s**\n\n", label)
	for _, value := range values {
		writeMarkdownQuote(builder, value)
	}
}

func reportStateLabel(state string) string {
	switch state {
	case "needs-evidence":
		return "Needs evidence"
	case "":
		return "Unreviewed"
	default:
		if state == "unreviewed" {
			return "Unreviewed"
		}
		return strings.ToUpper(state[:1]) + state[1:]
	}
}

func writeMarkdownQuote(builder *strings.Builder, text string) {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")
	for _, line := range strings.Split(text, "\n") {
		builder.WriteString("> ")
		builder.WriteString(line)
		builder.WriteString("\n")
	}
}
