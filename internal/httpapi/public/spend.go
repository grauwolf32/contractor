package public

import (
	"fmt"
	"net/http"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// A signed date-only continuation from a previous release used an exclusive
// midnight. Its last included PostgreSQL timestamp preserves that snapshot.
func parseRunAnalyticsCutoff(value string) (time.Time, error) {
	if len(value) == len(time.DateOnly) {
		end, err := time.Parse(time.DateOnly, value)
		return end.Add(-time.Microsecond), err
	}
	return time.Parse(time.RFC3339Nano, value)
}

func validSpendFacet(facet, value string) bool {
	switch facet {
	case "project":
		return value == "~standalone" || contracts.ValidResourceID(value)
	case "workflow":
		return contracts.ValidName(value)
	case "model":
		m, ok := strings.CutPrefix(value, "model:")
		return value == "other" || value == "unattributed" || ok && len(m) > 0 && utf8.RuneCountInString(m) <= 256 && utf8.ValidString(m) && strings.TrimSpace(m) == m && strings.IndexFunc(m, unicode.IsControl) < 0
	case "day":
		_, err := time.Parse(time.DateOnly, value)
		return err == nil
	case "coverage":
		return value == "complete" || value == "partial" || value == "unavailable"
	case "state":
		return value == "failed" || value == "cancelled" || value == "succeeded"
	case "source":
		return value == "reported" || value == "estimated"
	default:
		return false
	}
}

func (h *runHandlers) runSpend(w http.ResponseWriter, r *http.Request) error {
	q, limit, encoded, err := pageQuery(r.URL.RawQuery, "days", "scope", "projectId", "group", "order", "facet", "value")
	if err != nil {
		return err
	}
	scope, err := runAnalyticsScope(q)
	if err != nil {
		return err
	}
	p := runstore.SpendQuery{OwnerID: principalUserID(r.Context()), Scope: scope, Days: 7, End: h.Now().UTC().Truncate(time.Microsecond),
		ProjectID: q.Get("projectId"), Group: q.Get("group"), Order: q.Get("order"), Facet: q.Get("facet"), Value: q.Get("value"), Limit: pagelimit.FetchRows(limit)}
	if q.Get("days") == "30" {
		p.Days = 30
	} else if q.Has("days") && q.Get("days") != "7" {
		return errInvalidRequest
	}
	if !q.Has("group") {
		p.Group = "project"
	}
	if !q.Has("order") {
		p.Order = "spend"
	}
	if q.Has("projectId") && !contracts.ValidResourceID(p.ProjectID) || (q.Has("facet") || q.Has("value")) && (p.Group != "run" || !validSpendFacet(p.Facet, p.Value)) {
		return errInvalidRequest
	}
	switch p.Group {
	case "project", "workflow", "model":
		if p.Order != "spend" && p.Order != "count" && p.Order != "average" && !(p.Order == "change" && p.Group != "model") {
			return errInvalidRequest
		}
	case "run":
		if p.Order != "spend" && p.Order != "latest" {
			return errInvalidRequest
		}
	default:
		return errInvalidRequest
	}
	kind := fmt.Sprintf("run-spend:%q:%s:%d:%q:%q:%q:%q:%q", p.OwnerID, p.Scope, p.Days, p.ProjectID, p.Group, p.Order, p.Facet, p.Value)
	cursor, err := h.cursors.decodePageCursor(encoded, kind, 3)
	if err != nil {
		return err
	}
	if len(cursor) > 0 {
		p.End, err = parseRunAnalyticsCutoff(cursor[0])
		if err != nil {
			return errInvalidRequest
		}
		p.BeforeScore, p.BeforeTie = cursor[1], cursor[2]
	}
	value, err := h.Runs.RunSpend(r.Context(), p)
	if err != nil {
		return err
	}
	items, page, err := paginate(h.cursors, value.Items, limit, kind, func(last runstore.SpendRow) []string {
		return []string{p.End.Format(time.RFC3339Nano), last.Score, last.Tie}
	})
	if err != nil {
		return err
	}
	value.Items = items
	writeJSON(w, http.StatusOK, struct {
		runstore.SpendOverview
		AsOf time.Time        `json:"asOf"`
		Page pageInfoResponse `json:"page"`
	}{value, p.End, page})
	return nil
}
