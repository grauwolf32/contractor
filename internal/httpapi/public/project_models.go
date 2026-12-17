package public

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"slices"
	"strconv"

	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

type projectModelReader interface {
	GetModelSelection(context.Context) (config.ModelSelectionInfo, error)
}

type projectSettingsReader interface {
	GetSchedulerSettings(context.Context) (settingsstore.SchedulerSettings, error)
}

type projectModelResolver interface {
	ResolveProjectRunWorkflow(context.Context, string, resolved.CredentialLookup, *string) (resolved.ResolvedWorkflow, settingsstore.ModelSelectionPin, error)
	ResolveProjectAuditProfile(context.Context, string, *string) (auditprofile.PinnedProgram, settingsstore.ModelSelectionPin, error)
	ModelInventory() settingsstore.ModelInventory
}

type modelUse struct {
	Base         []string `json:"base"`
	Alternatives []string `json:"alternatives"`
}

type projectModelSelection struct {
	Digest   string                `json:"digest,omitempty"`
	Profiles *map[string]*modelUse `json:"profiles,omitempty"`

	ProjectRevision string                             `json:"projectRevision"`
	Source          string                             `json:"source"`
	Available       bool                               `json:"available"`
	ModelID         *string                            `json:"modelId,omitempty"`
	Selection       *settingsstore.ModelSelectionValue `json:"selection,omitempty"`
	ModelLimits     settingsstore.ModelLimits          `json:"modelLimits"`
}

func (h *projectHandlers) getProjectModelSelection(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Cache-Control", "no-store")
	query, err := exactQuery(r.URL.RawQuery, "workflow", "auditProfile")
	if err != nil || len(query) > 1 {
		return errInvalidRequest
	}
	for k := range query {
		if _, err := resolved.ParseSelector(query.Get(k)); err != nil {
			return errInvalidRequest
		}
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
	settings, err := h.settings.GetSchedulerSettings(ctx)
	if err != nil {
		return err
	}
	v := projectModelSelection{ProjectRevision: strconv.FormatUint(project.Revision, 10), Source: "server", Available: true, ModelID: project.ModelID, ModelLimits: settingsstore.ModelLimits{}}
	for k := range query {
		if err := h.previewProjectModels(ctx, project, k, query.Get(k), settings, &v); err != nil {
			return err
		}
		return writeProjectModels(w, v)
	}
	info, err := h.models.GetModelSelection(ctx)
	if err != nil {
		return err
	}
	v.Selection = info.Selection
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
	return writeProjectModels(w, v)
}

func writeProjectModels(w http.ResponseWriter, v projectModelSelection) error {
	for _, n := range v.ModelLimits {
		if n < 1 {
			return settingsstore.ErrInvariant
		}
	}
	b, err := json.Marshal(v)
	if err != nil || len(b) > 1<<20 {
		return settingsstore.ErrInvariant
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(b)
	return nil
}

func (h *projectHandlers) previewProjectModels(ctx context.Context, project projectstore.Project, kind, selector string, settings settingsstore.SchedulerSettings, v *projectModelSelection) error {
	inv := h.ModelResolver.ModelInventory()
	usage := map[string]*modelUse{}
	if project.ModelID != nil {
		v.Source = "project"
	} else if inv.Digest == settingsstore.CatalogFreeDigest {
		v.Source = "workflow"
	}
	var pin settingsstore.ModelSelectionPin
	var err error
	var selected any
	if kind == "workflow" {
		var workflow resolved.ResolvedWorkflow
		workflow, pin, err = h.ModelResolver.ResolveProjectRunWorkflow(ctx, selector, h.ModelCredentials, project.ModelID)
		if err == nil {
			groupModelUse(usage, inv, workflow)
			selected = workflow
		}
	} else {
		var profile auditprofile.PinnedProgram
		profile, pin, err = h.ModelResolver.ResolveProjectAuditProfile(ctx, selector, project.ModelID)
		if err == nil {
			for _, workflow := range profile.Workflows {
				groupModelUse(usage, inv, workflow)
			}
			selected = profile.Ref.Digest
		}
	}
	if errors.Is(err, settingsstore.ErrModelSelectionInvalid) {
		v.Available = false
		return nil
	}
	if err != nil {
		if errors.Is(err, settingsstore.ErrModelSelectionRead) || errors.Is(err, resolved.ErrCredentialLookup) || ctx.Err() != nil {
			return err
		}
		return errInvalidRequest
	}
	if pin.CatalogDigest != "" {
		pin.ProjectRevision = project.Revision
	}
	if len(usage) > 32 || usage[""] != nil {
		return settingsstore.ErrInvariant
	}
	for id, use := range usage {
		v.ModelLimits[id] = settings.ModelLimits[id]
		slices.Sort(use.Base)
		slices.Sort(use.Alternatives)
	}
	if len(usage) == 0 {
		v.ModelID = nil
		v.Source = "workflow"
	}
	v.Profiles = &usage
	v.Digest, err = pin.ReviewDigest(project.ProjectID, kind, selector, selected)
	return err
}

func groupModelUse(usage map[string]*modelUse, inv settingsstore.ModelInventory, w resolved.ResolvedWorkflow) {
	add := func(cfg resolved.ResolvedStageExecutionConfig, alternate bool) {
		cfg.VisitModelRoutes(func(alias, origin string) {
			id := inv.Profile(alias)
			if usage[id] == nil {
				usage[id] = &modelUse{Base: []string{}, Alternatives: []string{}}
			}
			origins := &usage[id].Base
			if alternate {
				origins = &usage[id].Alternatives
			}
			if !slices.Contains(*origins, origin) {
				*origins = append(*origins, origin)
			}
		})
	}
	for _, stage := range w.Stages {
		add(stage.ExecutionConfig, false)
		for _, item := range stage.On.Actions() {
			if esc := item.Action.Escalate; esc != nil {
				add(esc.ExecutionConfig.Effective, true)
			}
		}
	}
}
