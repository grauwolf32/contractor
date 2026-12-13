package public

import (
	"github.com/grauwolf32/contractor/internal/auditservice"
	"net/http"
)

func (h *auditHandlers) reviewFindingDuplicates(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Cache-Control", "no-store")
	if _, err := exactQuery(r.URL.RawQuery); err != nil {
		return err
	}
	if err := requireJSONMediaType(r); err != nil {
		return err
	}
	var body struct {
		Findings []auditservice.DuplicateFindingSelection `json:"findings" strictjson:"required"`
	}
	if err := decodeJSON(w, r, &body); err != nil {
		return err
	}
	result, err := h.Audits.ReviewFindingDuplicates(r.Context(), principalUserID(r.Context()), r.PathValue("projectId"), body.Findings)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, result)
	return nil
}

func (h *auditHandlers) confirmFindingDuplicates(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Cache-Control", "no-store")
	if _, err := exactQuery(r.URL.RawQuery); err != nil {
		return err
	}
	if err := requireJSONMediaType(r); err != nil {
		return err
	}
	key, err := requireIdempotencyKey(r)
	if err != nil {
		return err
	}
	var body auditservice.ConfirmFindingDuplicatesParams
	if err := decodeJSON(w, r, &body); err != nil {
		return err
	}
	body.OwnerID = principalUserID(r.Context())
	body.ProjectID = r.PathValue("projectId")
	body.IdempotencyKey = key
	result, err := h.Audits.ConfirmFindingDuplicates(r.Context(), body)
	if err != nil {
		return err
	}
	if result.Replayed {
		w.Header().Set("Idempotency-Replayed", "true")
	}
	writeJSON(w, http.StatusOK, result)
	return nil
}
