package public

import (
	"net/http"
	"time"

	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalstore"
)

func (h *evalHandlers) evalLeaderboard(w http.ResponseWriter, r *http.Request) error {
	q, limit, err := evalQuery(r)
	if err != nil {
		return err
	}
	cursor, err := h.readEvalCursor(r, q, 2)
	if err != nil {
		return err
	}
	p := evalstore.LeaderboardParams{OwnerID: principalUserID(r.Context()), ExperimentID: r.PathValue("id"), Limit: limit, Snapshot: cursor.Snapshot}
	if len(cursor.Position) > 0 {
		at, err := time.Parse(time.RFC3339Nano, cursor.Position[0])
		if err != nil {
			return evaldomain.Failure("eval_invalid")
		}
		p.AfterCreatedAt = &at
		p.AfterID = cursor.Position[1]
	}
	data, err := h.Evals.Leaderboard(r.Context(), p)
	if err != nil {
		return err
	}
	page, err := h.evalPage(r, q, data.HasMore, data.Snapshot, data.LastTime.Format(time.RFC3339Nano), data.LastID)
	if err != nil {
		return err
	}
	if p.ExperimentID == "" {
		evalJSON(w, http.StatusOK, "LeaderboardSeriesPage", map[string]any{"items": data.Series, "page": page})
	} else {
		evalJSON(w, http.StatusOK, "LeaderboardEntryPage", map[string]any{"items": data.Entries, "page": page})
	}
	return nil
}
