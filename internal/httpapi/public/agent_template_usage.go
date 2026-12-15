package public

import (
	"fmt"
	"net/http"
	"strconv"

	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
)

const agentTemplateWorkflowBindingsCursorKind = "agent-template-workflow-bindings"

type agentTemplateWorkflowBindingPageResponse struct {
	Items []config.AgentTemplateWorkflowBinding `json:"items"`
	Page  pageInfoResponse                      `json:"page"`
}

func (h *catalogHandlers) listAgentTemplateWorkflowBindings(w http.ResponseWriter, r *http.Request) error {
	_, limit, encodedCursor, err := pageQuery(r.URL.RawQuery)
	if err != nil {
		return err
	}
	selector := r.PathValue("name") + "@" + r.PathValue("version")
	if _, err := resolved.ParseSelector(selector); err != nil {
		return fmt.Errorf("%w: invalid AgentTemplate selector", errInvalidRequest)
	}
	index, err := h.Config.AgentTemplateWorkflowBindings(selector)
	if err != nil {
		return err
	}
	cursorKind := catalogPageCursorKind(
		agentTemplateWorkflowBindingsCursorKind+":"+selector,
		catalogQuery{}, index.SourceFingerprint,
	)
	cursor, err := h.cursors.decodePageCursor(encodedCursor, cursorKind, 1)
	if err != nil {
		return err
	}

	after := 0
	if len(cursor) > 0 {
		after, err = strconv.Atoi(cursor[0])
		if err != nil || after <= 0 || strconv.Itoa(after) != cursor[0] {
			return errInvalidRequest
		}
	}
	pageItems := index.Page(after, pagelimit.FetchRows(limit))
	if pageItems == nil {
		return errInvalidRequest
	}
	pageItems, page, err := paginate(h.cursors, pageItems, limit, cursorKind, func(config.AgentTemplateWorkflowBinding) []string {
		// The sealed key belongs to this selector and snapshot. Even the
		// longest allowed names therefore fit the shared cursor bound.
		return []string{strconv.Itoa(after + limit)}
	})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, agentTemplateWorkflowBindingPageResponse{
		Items: pageItems, Page: page,
	})
	return nil
}
