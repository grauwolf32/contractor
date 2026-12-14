package public

import (
	"fmt"
	"net/http"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func validTimingFacet(facet, value string) bool {
	switch facet {
	case "project", "workflow", "day":
		return validSpendFacet(facet, value)
	case "timing":
		return value == "missing" || value == "p90"
	}
	return false
}

func (h *runHandlers) runPerformance(w http.ResponseWriter, r *http.Request) error {
	q, limit, encoded, err := pageQuery(r.URL.RawQuery, "days", "scope", "projectId", "group", "order", "facet", "value")
	if err != nil {
		return err
	}
	scope, err := runAnalyticsScope(q)
	if err != nil {
		return err
	}
	p := runstore.PerformanceQuery{OwnerID: principalUserID(r.Context()), Scope: scope, Days: 7, End: h.Now().UTC().Truncate(time.Microsecond),
		ProjectID: q.Get("projectId"), Group: q.Get("group"), Order: q.Get("order"), Facet: q.Get("facet"), Value: q.Get("value"), Limit: pagelimit.FetchRows(limit)}
	if q.Get("days") == "30" {
		p.Days = 30
	} else if q.Has("days") && q.Get("days") != "7" {
		return errInvalidRequest
	}
	if !q.Has("group") {
		p.Group = "workflow"
	}
	if !q.Has("order") {
		p.Order = "elapsed"
	}
	if q.Has("projectId") && !contracts.ValidResourceID(p.ProjectID) || (q.Has("facet") || q.Has("value")) && (p.Group != "run" || !validTimingFacet(p.Facet, p.Value)) {
		return errInvalidRequest
	}
	switch p.Group {
	case "workflow", "project":
		if p.Order != "elapsed" && p.Order != "p90" && p.Order != "count" && p.Order != "change" {
			return errInvalidRequest
		}
	case "run":
		if p.Order != "elapsed" && p.Order != "before" && p.Order != "after" {
			return errInvalidRequest
		}
	default:
		return errInvalidRequest
	}
	kind := fmt.Sprintf("run-performance:%q:%s:%d:%q:%q:%q:%q:%q", p.OwnerID, p.Scope, p.Days, p.ProjectID, p.Group, p.Order, p.Facet, p.Value)
	cursor, err := h.cursors.decodePageCursor(encoded, kind, 3)
	if err != nil {
		return err
	}
	if len(cursor) > 0 {
		p.End, err = time.Parse(time.RFC3339Nano, cursor[0])
		if err != nil {
			return errInvalidRequest
		}
		p.BeforeScore, p.BeforeTie = cursor[1], cursor[2]
	}
	value, err := h.Runs.RunPerformance(r.Context(), p)
	if err != nil {
		return err
	}
	items, page, err := paginate(h.cursors, value.Items, limit, kind, func(last runstore.TimingRow) []string {
		return []string{p.End.Format(time.RFC3339Nano), last.Score, last.Tie}
	})
	if err != nil {
		return err
	}
	value.Items = items
	writeJSON(w, http.StatusOK, struct {
		runstore.PerformanceOverview
		AsOf time.Time        `json:"asOf"`
		Page pageInfoResponse `json:"page"`
	}{value, p.End, page})
	return nil
}
