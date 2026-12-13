package public

import (
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts/runlabels"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
)

func parseAuditStates(value string) ([]auditstore.AuditState, error) {
	if value == "" {
		return nil, nil
	}
	parts := strings.Split(value, ",")
	if len(parts) > 10 {
		return nil, errInvalidRequest
	}
	states := make([]auditstore.AuditState, 0, len(parts))
	seen := make(map[auditstore.AuditState]bool)
	for _, part := range parts {
		state := auditstore.AuditState(part)
		if !state.Valid() {
			return nil, errInvalidRequest
		}
		if !seen[state] {
			states = append(states, state)
			seen[state] = true
		}
	}
	sort.Slice(states, func(i, j int) bool { return states[i] < states[j] })
	return states, nil
}

func auditStateKey(states []auditstore.AuditState) string {
	parts := make([]string, len(states))
	for i, state := range states {
		parts[i] = string(state)
	}
	return strings.Join(parts, ",")
}

func (h *auditHandlers) ownerListPosition(cursorValue, kind string) (*time.Time, string, error) {
	cursor, err := h.cursors.decodePageCursor(cursorValue, kind, 2)
	if err != nil || len(cursor) == 0 {
		return nil, "", err
	}
	createdAt, err := time.Parse(time.RFC3339Nano, cursor[0])
	if err != nil || createdAt.IsZero() {
		return nil, "", errInvalidRequest
	}
	return &createdAt, cursor[1], nil
}

func findingPosition(row auditstore.ProjectFindingSummary) []string {
	if e := row.Evaluation; e != nil {
		return []string{e.ObservedAt.UTC().Format(time.RFC3339Nano), e.ReceiptID}
	}
	return []string{row.CreatedAt.UTC().Format(time.RFC3339Nano), row.FindingID}
}

func (h *auditHandlers) listOwnerFindings(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Cache-Control", "no-store")
	query, limit, cursor, err := pageQuery(r.URL.RawQuery, "state", "verdict", "severity", "scope", "evalId", "variant", "caseId", "sample", "managedOnly")
	if err != nil {
		return err
	}
	evaluation, err := evaluationScope(query, false)
	if err != nil {
		return err
	}
	params := auditstore.OwnerFindingListParams{EvalOnly: evaluation, OwnerID: principalUserID(r.Context()), Limit: pagelimit.FetchRows(limit)}
	for _, key := range []string{"evalId", "variant", "caseId", "sample"} {
		if !query.Has(key) {
			continue
		}
		value := query.Get(key)
		if !evaluation || value == "" || runlabels.ValidateRunMetadataLabel("eval.id", value) != nil {
			return errInvalidRequest
		}
		if params.EvalFilter == nil {
			params.EvalFilter = map[string]string{}
		}
		params.EvalFilter[key] = value
	}
	if query.Has("managedOnly") {
		if !evaluation || (query.Get("managedOnly") != "true" && query.Get("managedOnly") != "false") {
			return errInvalidRequest
		}
		params.ManagedOnly = query.Get("managedOnly") == "true"
	}
	if values, ok := query["state"]; ok {
		state := auditstore.FindingState(values[0])
		if !state.Valid() {
			return errInvalidRequest
		}
		params.State = &state
	}
	if values, ok := query["verdict"]; ok {
		if values[0] == "needs_review" {
			params.NeedsReview = true
		} else {
			verdict := auditstore.AnalystVerdict(values[0])
			if verdict != auditstore.VerdictTruePositive && verdict != auditstore.VerdictFalsePositive {
				return errInvalidRequest
			}
			params.Verdict = &verdict
		}
	}
	if values, ok := query["severity"]; ok {
		severity := auditstore.FindingSeverity(values[0])
		if !severity.Valid() {
			return errInvalidRequest
		}
		params.Severity = &severity
	}
	query.Del("cursor")
	query.Del("limit")
	kind := "owner-findings:" + params.OwnerID + ":" + query.Encode()
	params.BeforeCreatedAt, params.BeforeFindingID, err = h.ownerListPosition(cursor, kind)
	if err != nil {
		return err
	}
	window, err := h.Audits.ListOwnerFindings(r.Context(), params)
	if err != nil {
		return err
	}
	items := window.Items
	items, page, err := paginate(h.cursors, items, limit, kind, findingPosition)
	if err != nil {
		return err
	}
	if last := window.ContinueBefore; last != nil {
		cursor, err := h.cursors.encodePageCursor(kind, findingPosition(*last)...)
		if err != nil {
			return err
		}
		page = pageInfoResponse{HasMore: true, NextCursor: &cursor}
	}
	if items == nil {
		items = []auditstore.ProjectFindingSummary{}
	}
	writeJSON(w, http.StatusOK, struct {
		Items []auditstore.ProjectFindingSummary `json:"items"`
		Page  pageInfoResponse                   `json:"page"`
	}{items, page})
	return nil
}
