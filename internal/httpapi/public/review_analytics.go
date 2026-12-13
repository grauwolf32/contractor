package public

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
)

func validReviewQuery(p auditstore.AnalyticsQuery) bool {
	if !slices.Contains([]string{"oldest", "newest", "severity", "delay", "latest"}, p.Order) {
		return false
	}
	switch p.Group {
	case "open", "incoming", "decisions", "all", "binary", "timed", "confirmed", "rejected", "duplicate", "changed", "priority", "cohort", "evidence", "review":
		return p.Value == ""
	case "project":
		return contracts.ValidResourceID(p.Value)
	case "age":
		return slices.Contains([]string{"day", "three", "week", "two", "older"}, p.Value)
	case "day":
		_, err := time.Parse(time.DateOnly, p.Value)
		return err == nil
	case "cell":
		a, b, _ := strings.Cut(p.Value, ":")
		levels := []string{"informational", "low", "medium", "high", "critical"}
		return slices.Contains(levels, a) && slices.Contains(levels, b)
	}
	return false
}

func validEfficiencyQuery(p auditstore.AnalyticsQuery) bool {
	if p.Group != "check" && (p.Group != "type" && p.Group != "project" || p.Facet != "" || p.Order == "latest") {
		return false
	}
	if !slices.Contains([]string{"spend", "count", "confirmed", "unit", "coverage", "latest", "mean", "pending"}, p.Order) {
		return false
	}
	switch p.Facet {
	case "type":
		return contracts.ValidResourceID(p.Value)
	case "project":
		return contracts.ValidResourceID(p.Value)
	case "", "open", "confirmed", "incomplete":
		return p.Value == ""
	}
	return false
}

func (h *auditHandlers) analyticsQuery(r *http.Request, review bool) (auditstore.AnalyticsQuery, string, error) {
	var p auditstore.AnalyticsQuery
	q, limit, encoded, err := pageQuery(r.URL.RawQuery, "projectId", "days", "group", "order", "facet", "value")
	if err != nil {
		return p, "", err
	}
	p = auditstore.AnalyticsQuery{OwnerID: principalUserID(r.Context()), ProjectID: q.Get("projectId"), Days: 7, AsOf: time.Now().UTC(), Limit: pagelimit.FetchRows(limit),
		Group: q.Get("group"), Order: q.Get("order"), Facet: q.Get("facet"), Value: q.Get("value")}
	if q.Get("days") == "30" {
		p.Days = 30
	} else if q.Has("days") && q.Get("days") != "7" {
		return p, "", errInvalidRequest
	}
	if q.Has("projectId") && !contracts.ValidResourceID(p.ProjectID) || q.Has("value") && p.Value == "" || q.Has("facet") && (review || p.Facet == "") {
		return p, "", errInvalidRequest
	}
	if !q.Has("group") {
		p.Group = "type"
		if review {
			p.Group = "open"
		}
	}
	if !q.Has("order") {
		p.Order = "spend"
		if review {
			p.Order = "oldest"
		}
	}
	if review && !validReviewQuery(p) || !review && !validEfficiencyQuery(p) {
		return p, "", errInvalidRequest
	}
	kind := fmt.Sprintf("review:%t:%q:%q:%d:%q:%q:%q:%q", review, p.OwnerID, p.ProjectID, p.Days, p.Group, p.Order, p.Facet, p.Value)
	values, err := h.cursors.decodePageCursor(encoded, kind, 3)
	if err != nil {
		return p, "", err
	}
	if len(values) > 0 {
		p.AsOf, err = time.Parse(time.RFC3339Nano, values[0])
		if err != nil {
			return p, "", errInvalidRequest
		}
		p.BeforeScore, p.BeforeTie = values[1], values[2]
	}
	return p, kind, nil
}

func analyticsPage[T any](c pageCursors, items []T, p auditstore.AnalyticsQuery, kind string, pos auditstore.AnalyticsPosition) ([]T, pageInfoResponse, error) {
	return paginate(c, items, p.Limit-1, kind, func(T) []string { return []string{p.AsOf.Format(time.RFC3339Nano), pos.Score, pos.Tie} })
}

func (h *auditHandlers) reviewAnalytics(w http.ResponseWriter, r *http.Request) error {
	p, kind, err := h.analyticsQuery(r, true)
	if err != nil {
		return err
	}
	v, err := h.Audits.ReviewAnalytics(r.Context(), p)
	if err != nil {
		return err
	}
	items, page, err := analyticsPage(h.cursors, v.Items, p, kind, v.Continuation)
	if err != nil {
		return err
	}
	v.Items = items
	writeJSON(w, http.StatusOK, struct {
		auditstore.ReviewAnalytics
		Page pageInfoResponse `json:"page"`
	}{v, page})
	return nil
}

func (h *auditHandlers) checkEfficiency(w http.ResponseWriter, r *http.Request) error {
	p, kind, err := h.analyticsQuery(r, false)
	if err != nil {
		return err
	}
	v, err := h.Audits.CheckEfficiency(r.Context(), p)
	if err != nil {
		return err
	}
	items, page, err := analyticsPage(h.cursors, v.Items, p, kind, v.Continuation)
	if err != nil {
		return err
	}
	v.Items = items
	writeJSON(w, http.StatusOK, struct {
		auditstore.CheckEfficiency
		Page pageInfoResponse `json:"page"`
	}{v, page})
	return nil
}
