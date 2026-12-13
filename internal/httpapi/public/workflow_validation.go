package public

import (
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/grauwolf32/contractor/internal/config"
)

const (
	maxWorkflowIssueBytes   = 512
	maxWorkflowVerdictBytes = 4 << 10
)

type workflowDraftValidation struct {
	Valid bool                       `json:"valid"`
	Issue *config.WorkflowDraftIssue `json:"issue,omitempty"`
}

func (h *catalogHandlers) validateWorkflowDraft(w http.ResponseWriter, r *http.Request) error {
	if err := requireJSONMediaType(r); err != nil {
		return err
	}
	if _, err := exactQuery(r.URL.RawQuery); err != nil {
		return err
	}
	var request struct {
		ManifestYAML string `json:"manifestYaml"`
	}
	if err := decodeJSON(w, r, &request); err != nil {
		return err
	}
	if request.ManifestYAML == "" {
		return fmt.Errorf("%w: manifestYaml is required", errInvalidRequest)
	}
	if err := r.Context().Err(); err != nil {
		return err
	}
	issue, err := h.Config.ValidateWorkflowDraft(request.ManifestYAML)
	if err != nil {
		return err
	}
	if err := r.Context().Err(); err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, draftVerdict(issue))
	return nil
}

func draftVerdict(issue *config.WorkflowDraftIssue) workflowDraftValidation {
	if issue == nil {
		return workflowDraftValidation{Valid: true}
	}
	// Only fixed resolver guidance is public. Defend the response boundary
	// against future longer guidance and account for JSON escaping and newline.
	safe := *issue
	if len(safe.Message) > maxWorkflowIssueBytes {
		safe.Message = "Check the Workflow definition and installed references."
	}
	result := workflowDraftValidation{Issue: &safe}
	if len(safe.Path) > maxWorkflowVerdictBytes {
		safe.Path = ""
	}
	if data, err := json.Marshal(result); err != nil || len(data)+1 > maxWorkflowVerdictBytes {
		safe.Path = ""
	}
	return result
}
