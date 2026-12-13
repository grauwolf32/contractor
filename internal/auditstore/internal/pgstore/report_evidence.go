package pgstore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

const (
	reportEvidenceExcerptBytes = 1024
	reportEvidenceExcerptLines = 20
)

var errReportHydrationBudget = errors.New("Audit report Markdown hydration budget reached")

type reportArtifactCache struct {
	store    reportExactReader
	maxReads int
	maxBytes int64
	reads    int
	used     int64
	items    map[string]artifacts.ReadResult
}

func newReportArtifactCache(store reportExactReader, maxReads int, maxBytes int64) *reportArtifactCache {
	return &reportArtifactCache{store: store, maxReads: maxReads, maxBytes: maxBytes, items: map[string]artifacts.ReadResult{}}
}

func (c *reportArtifactCache) read(ctx context.Context, scopeKind, scopeID string, exact auditstore.ExactArtifact) (artifacts.ReadResult, error) {
	if !exact.HasMetadata() || exact.Validate() != nil {
		return artifacts.ReadResult{}, errReportInvalid
	}
	revision := ""
	if exact.Ref.Revision != nil {
		revision = *exact.Ref.Revision
	}
	key := strings.Join([]string{scopeKind, scopeID, exact.Ref.Namespace, exact.Ref.Name, revision, exact.Digest, exact.MediaType, fmt.Sprint(exact.SizeBytes)}, "\x00")
	if read, ok := c.items[key]; ok {
		return read, nil
	}
	if c.reads >= c.maxReads || exact.SizeBytes > c.maxBytes-c.used {
		return artifacts.ReadResult{}, errReportHydrationBudget
	}
	read, err := c.store.ReadExact(ctx, scopeKind, scopeID, exact)
	if err != nil {
		return artifacts.ReadResult{}, err
	}
	if int64(len(read.Payload.Data)) != exact.SizeBytes || read.Payload.MediaType != exact.MediaType {
		return artifacts.ReadResult{}, errReportInvalid
	}
	c.reads++
	c.used += exact.SizeBytes
	c.items[key] = read
	return read, nil
}

func renderFindingEvidence(ctx context.Context, cache *reportArtifactCache, finding auditstore.ReportFindingEntry) (string, error) {
	var result strings.Builder
	if len(finding.Claim.Locations) > 0 {
		locations := make([]string, 0, len(finding.Claim.Locations))
		for _, location := range finding.Claim.Locations {
			locations = append(locations, formatFindingLocation(location))
		}
		writeEvidenceFence(&result, "text", compactEvidenceExcerpt(strings.Join(locations, "\n")))
	}
	for _, exchange := range finding.Claim.HTTPExchanges {
		for _, attempt := range exchange.Attempts {
			text, err := formatFindingHTTPAttempt(attempt)
			if err != nil {
				return "", err
			}
			writeEvidenceFence(&result, "http", compactEvidenceExcerpt(text))
		}
	}
	for _, exact := range finding.Evidence {
		evidence, err := renderExactEvidence(ctx, cache, "project", finding.ProjectID, exact, 0)
		if errors.Is(err, errReportHydrationBudget) {
			writeMarkdownQuote(&result, "Further exact evidence not hydrated after the section read budget; see report.json.")
			break
		}
		if err != nil {
			return "", err
		}
		result.WriteString(evidence)
	}
	if result.Len() == 0 {
		result.WriteString("No evidence projection was retained.\n\n")
	}
	return result.String(), nil
}

func formatFindingLocation(location auditdomain.FindingLocation) string {
	if location.File != "" {
		switch {
		case location.Line != nil:
			return fmt.Sprintf("%s:%d", location.File, *location.Line)
		case location.Range != nil:
			return fmt.Sprintf("%s:%d-%d", location.File, location.Range.StartLine, location.Range.EndLine)
		default:
			return location.File
		}
	}
	if location.Method != "" {
		return location.Method + " " + location.URL
	}
	return location.URL
}

func formatFindingHTTPAttempt(attempt auditdomain.FindingHTTPAttempt) (string, error) {
	request, err := formatStructuredHTTP(attempt.Method+" "+attempt.URL+" HTTP/1.1", attempt.Headers, attempt.BodyBase64)
	if err != nil {
		return "", err
	}
	if attempt.Error != "" {
		return request + "\n[request error: " + attempt.Error + "]", nil
	}
	if attempt.Status == nil {
		return "", errReportInvalid
	}
	response, err := formatStructuredHTTP(fmt.Sprintf("HTTP/1.1 %d", *attempt.Status), attempt.ResponseHeaders, "")
	if err != nil {
		return "", err
	}
	return request + "\n\n" + response, nil
}

func renderExactEvidence(ctx context.Context, cache *reportArtifactCache, scopeKind, scopeID string, exact auditstore.ExactArtifact, depth int) (string, error) {
	read, err := cache.read(ctx, scopeKind, scopeID, exact)
	if err != nil {
		return "", err
	}
	var result strings.Builder
	revision := ""
	if exact.Ref.Revision != nil {
		revision = *exact.Ref.Revision
	}
	fmt.Fprintf(&result, "*Artifact:* `%s/%s@%s`\n\n", exact.Ref.Namespace, exact.Ref.Name, revision)

	if exact.MediaType == auditdomain.HTTPExchangeMediaType {
		exchange, err := auditdomain.DecodeHTTPExchangeArtifact(read.Payload.Data)
		if err != nil {
			return "", errReportInvalid
		}
		if err := writeCapturedHTTPExchange(&result, exchange.Capture); err != nil {
			return "", err
		}
		return result.String(), nil
	}

	if isAuditEvidenceRecord(read.Payload.Data) {
		var record auditcontract.EvidenceRecord
		if strictjson.Decode(read.Payload.Data, &record) != nil || record.Validate() != nil {
			return "", errReportInvalid
		}
		writeEvidenceFence(&result, "text", compactEvidenceExcerpt(record.Interpretation))
		if depth > 0 {
			writeMarkdownQuote(&result, "Nested evidence sources omitted; see the exact artifact.")
			return result.String(), nil
		}
		for _, source := range record.Sources {
			if source.Validate() != nil || source.ScopeKind != "audit" && source.ScopeKind != "project" {
				return "", errReportInvalid
			}
			nested, err := renderExactEvidence(ctx, cache, source.ScopeKind, source.ScopeID, source.Exact(), depth+1)
			if err != nil {
				return "", err
			}
			result.WriteString(nested)
		}
		return result.String(), nil
	}

	text, language, textual := reportTextEvidence(exact, read.Payload)
	if !textual {
		writeMarkdownQuote(&result, fmt.Sprintf("Binary evidence omitted (%s, %d bytes); see the exact artifact.", exact.MediaType, exact.SizeBytes))
		return result.String(), nil
	}
	writeEvidenceFence(&result, language, compactEvidenceExcerpt(text))
	return result.String(), nil
}

func isAuditEvidenceRecord(data []byte) bool {
	var fields map[string]json.RawMessage
	if strictjson.Decode(data, &fields) != nil {
		return false
	}
	raw, ok := fields["schema"]
	if !ok {
		return false
	}
	var schema string
	return strictjson.Decode(raw, &schema) == nil && schema == "contractor.audit.evidence.v1"
}

func writeCapturedHTTPExchange(result *strings.Builder, capture auditdomain.CapturedHTTPExchange) error {
	for _, attempt := range capture.Attempts {
		if attempt.Request == nil {
			return errReportInvalid
		}
		request, err := formatCapturedHTTPMessage(attempt.Request.Method+" "+attempt.Request.URL+" HTTP/1.1", attempt.Request.Message)
		if err != nil {
			return err
		}
		writeEvidenceFence(result, "http", compactEvidenceExcerpt(request))
		if attempt.Response != nil {
			start := fmt.Sprintf("HTTP/1.1 %d", attempt.Response.Status)
			if !attempt.Response.Complete {
				start += " [incomplete response]"
			}
			response, err := formatCapturedHTTPMessage(start, attempt.Response.Message)
			if err != nil {
				return err
			}
			writeEvidenceFence(result, "http", compactEvidenceExcerpt(response))
		}
		if attempt.Error != "" {
			writeMarkdownQuote(result, "Capture error: "+attempt.Error)
		}
	}
	return nil
}

func formatCapturedHTTPMessage(startLine string, message auditdomain.HTTPMessage) (string, error) {
	switch message.Kind {
	case "raw":
		if message.DataBase64 == nil {
			return "", errReportInvalid
		}
		raw, err := decodeEvidenceBody(*message.DataBase64)
		if err != nil {
			return "", err
		}
		return raw, nil
	case "structured":
		if message.Headers == nil || message.BodyBase64 == nil {
			return "", errReportInvalid
		}
		return formatStructuredHTTP(startLine, *message.Headers, *message.BodyBase64)
	default:
		return "", errReportInvalid
	}
}

func formatStructuredHTTP(startLine string, headers []auditdomain.FindingHTTPHeader, bodyBase64 string) (string, error) {
	var result strings.Builder
	result.WriteString(startLine)
	result.WriteString("\n")
	for _, header := range headers {
		fmt.Fprintf(&result, "%s: %s\n", header.Name, header.Value)
	}
	body, err := decodeEvidenceBody(bodyBase64)
	if err != nil {
		return "", err
	}
	if body != "" {
		result.WriteString("\n")
		result.WriteString(body)
	}
	return result.String(), nil
}

func decodeEvidenceBody(encoded string) (string, error) {
	if encoded == "" {
		return "", nil
	}
	body, err := base64.StdEncoding.Strict().DecodeString(encoded)
	if err != nil {
		return "", errReportInvalid
	}
	if !utf8.Valid(body) || strings.ContainsRune(string(body), 0) {
		return fmt.Sprintf("[binary body: %d bytes]", len(body)), nil
	}
	return string(body), nil
}

func reportTextEvidence(exact auditstore.ExactArtifact, payload artifacts.Payload) (string, string, bool) {
	media := strings.ToLower(exact.MediaType)
	textual := strings.HasPrefix(media, "text/") || strings.Contains(media, "json") ||
		strings.Contains(media, "xml") || strings.Contains(media, "javascript") ||
		strings.Contains(media, "yaml") || media == "application/x-www-form-urlencoded"
	if !textual || !utf8.Valid(payload.Data) || strings.ContainsRune(string(payload.Data), 0) {
		return "", "", false
	}
	language := evidenceLanguage(media, path.Ext(exact.Ref.Name))
	return string(payload.Data), language, true
}

func evidenceLanguage(media, extension string) string {
	if strings.Contains(media, "json") {
		return "json"
	}
	if strings.Contains(media, "xml") {
		return "xml"
	}
	switch extension {
	case ".py":
		return "python"
	case ".go":
		return "go"
	case ".js":
		return "javascript"
	case ".ts":
		return "typescript"
	case ".java":
		return "java"
	case ".rb":
		return "ruby"
	case ".php":
		return "php"
	case ".sql":
		return "sql"
	case ".sh":
		return "shell"
	case ".yaml", ".yml":
		return "yaml"
	case ".json":
		return "json"
	case ".xml":
		return "xml"
	case ".html":
		return "html"
	case ".css":
		return "css"
	default:
		return "text"
	}
}

func compactEvidenceExcerpt(text string) string {
	const marker = "… [truncated; see exact artifact]"
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")
	lines := strings.Split(text, "\n")
	truncatedLines := len(lines) > reportEvidenceExcerptLines
	if truncatedLines {
		lines = lines[:reportEvidenceExcerptLines-1]
	}
	if len(lines) == reportEvidenceExcerptLines && len(strings.Join(lines, "\n")) > reportEvidenceExcerptBytes-len(marker)-1 {
		lines = lines[:reportEvidenceExcerptLines-1]
		truncatedLines = true
	}
	text = strings.Join(lines, "\n")
	truncatedBytes := len(text) > reportEvidenceExcerptBytes-len(marker)-1
	if truncatedBytes {
		limit := reportEvidenceExcerptBytes - len(marker) - 1
		for limit > 0 && !utf8.ValidString(text[:limit]) {
			limit--
		}
		text = text[:limit]
	}
	if truncatedLines || truncatedBytes {
		text += "\n" + marker
	}
	return text
}

func writeEvidenceFence(builder *strings.Builder, language, text string) {
	longest := 0
	for _, line := range strings.Split(text, "\n") {
		for index := 0; index < len(line); {
			if line[index] != '`' {
				index++
				continue
			}
			end := index
			for end < len(line) && line[end] == '`' {
				end++
			}
			longest = max(longest, end-index)
			index = end
		}
	}
	fence := strings.Repeat("`", max(3, longest+1))
	builder.WriteString(fence)
	builder.WriteString(language)
	builder.WriteString("\n")
	builder.WriteString(text)
	if !strings.HasSuffix(text, "\n") {
		builder.WriteString("\n")
	}
	builder.WriteString(fence)
	builder.WriteString("\n\n")
}
