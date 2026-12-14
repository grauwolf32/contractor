package public

import (
	"net/http"
	"strconv"

	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

type projectModelSelection struct {
	ProjectRevision string                             `json:"projectRevision"`
	Source          string                             `json:"source"`
	Available       bool                               `json:"available"`
	ModelID         *string                            `json:"modelId,omitempty"`
	Selection       *settingsstore.ModelSelectionValue `json:"selection,omitempty"`
	ModelLimits     settingsstore.ModelLimits          `json:"modelLimits"`
}

func (h *projectHandlers) getProjectModelSelection(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Cache-Control", "no-store")
	if _, err := exactQuery(r.URL.RawQuery); err != nil {
		return err
	}
	ctx := r.Context()
	project, err := h.Projects.Get(ctx, principalUserID(ctx), r.PathValue("projectId"))
	if err != nil {
		return err
	}
	if project.Kind != projectstore.KindProject {
		return projectstore.ErrNotFound
	}
	if project.Lifecycle == projectstore.LifecycleDeleting {
		return projectstore.ErrDeleting
	}
	info, err := h.models.GetModelSelection(ctx)
	if err != nil {
		return err
	}
	settings, err := h.settings.GetSchedulerSettings(ctx)
	if err != nil {
		return err
	}
	v := projectModelSelection{ProjectRevision: strconv.FormatUint(project.Revision, 10), Source: "server", Available: true, ModelID: project.ModelID, Selection: info.Selection, ModelLimits: settingsstore.ModelLimits{}}
	if project.ModelID != nil {
		v.Source = "project"
		v.Available = info.ValidateDefault(*project.ModelID) == nil
		v.Selection = nil
		if v.Available {
			v.Selection = &settingsstore.ModelSelectionValue{DefaultModel: *project.ModelID, Roles: map[string]string{}}
		}
	} else if !info.Configured {
		v.Source = "workflow"
		v.ModelLimits["*"] = settings.ModelLimits["*"]
	}
	if v.Selection != nil {
		add := func(id string) { v.ModelLimits[id] = settings.ModelLimits[id] }
		add(v.Selection.DefaultModel)
		for _, id := range v.Selection.Roles {
			add(id)
		}
	}
	for _, n := range v.ModelLimits {
		if n < 1 {
			return settingsstore.ErrInvariant
		}
	}
	writeJSON(w, http.StatusOK, v)
	return nil
}
