package public

import (
	"fmt"
	"net/http"
	"regexp"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/runstore"
)

var failureKey = regexp.MustCompile(`^(~other|[a-z][a-z0-9_]{0,127})$`)

func (h *runHandlers) runFailures(w http.ResponseWriter, r *http.Request) error {
	q, limit, encoded, err := pageQuery(r.URL.RawQuery, "days", "scope", "projectId", "cause")
	if err != nil {
		return err
	}
	eval, err := evaluationScope(q, false)
	if err != nil {
		return err
	}
	p := runstore.FailureQuery{OwnerID: principalUserID(r.Context()), Eval: eval, Days: 7, ProjectID: q.Get("projectId"), Cause: q.Get("cause"), Limit: pagelimit.FetchRows(limit), AsOf: h.Now().UTC()}
	if q.Has("days") {
		switch q.Get("days") {
		case "7":
		case "30":
			p.Days = 30
		default:
			return errInvalidRequest
		}
	}
	if q.Has("projectId") && !contracts.ValidResourceID(p.ProjectID) || q.Has("cause") && !failureKey.MatchString(p.Cause) {
		return errInvalidRequest
	}
	// Freeze the upper boundary for subsequent pages, including across UTC midnight.
	kind := fmt.Sprintf("run-failures:%q:%t:%d:%q:%q", p.OwnerID, p.Eval, p.Days, p.ProjectID, p.Cause)
	cursor, err := h.cursors.decodePageCursor(encoded, kind, 3)
	if err != nil {
		return err
	}
	if len(cursor) > 0 {
		upper, e1 := time.Parse(time.RFC3339Nano, cursor[0])
		before, e2 := time.Parse(time.RFC3339Nano, cursor[1])
		if e1 != nil || e2 != nil || !contracts.ValidResourceID(cursor[2]) {
			return errInvalidRequest
		}
		p.AsOf = upper
		p.Before = &before
		p.BeforeID = cursor[2]
	}
	value, err := h.Runs.RunFailures(r.Context(), p)
	if err != nil {
		return err
	}
	items, page, err := paginate(h.cursors, value.Items, limit, kind, func(last runstore.FailedRun) []string {
		return []string{p.AsOf.Format(time.RFC3339Nano), last.FinishedAt.UTC().Format(time.RFC3339Nano), last.RunID}
	})
	if err != nil {
		return err
	}
	value.Items = items
	writeJSON(w, http.StatusOK, struct {
		runstore.FailureOverview
		Page pageInfoResponse `json:"page"`
	}{value, page})
	return nil
}
