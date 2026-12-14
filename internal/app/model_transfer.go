package app

import (
	"context"
	"fmt"

	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/evaldomain"
	"github.com/grauwolf32/contractor/internal/evalservice"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/jackc/pgx/v5"
)

type offlineAllocation struct {
	allocation           settingsstore.ModelAllocation
	models               config.OfflineModels
	revision             uint64
	checked, unavailable int
}

func (p *offlineAllocation) apply(ctx context.Context, tx pgx.Tx) error {
	p.checked = 0
	store := settingsstore.NewPostgresTxStore(tx)
	var saved bool
	if err := tx.QueryRow(ctx, "SELECT EXISTS(SELECT FROM model_selection_settings)").Scan(&saved); err != nil {
		return err
	}
	if saved {
		selection, err := store.GetModelSelection(ctx)
		if err != nil {
			return err
		}
		if err = p.models.ValidateSelection(selection.Value); err != nil {
			return fmt.Errorf("saved deployment selection is unavailable: %w", err)
		}
	}
	// Project preferences are not executable snapshots. Report only an aggregate.
	valid := []string{}
	for id := range p.models.Inventory.Defaults {
		if p.models.ValidateSelection(settingsstore.ModelSelectionValue{DefaultModel: id, Roles: map[string]string{}}) == nil {
			valid = append(valid, id)
		}
	}
	if err := tx.QueryRow(ctx, "SELECT count(*) FROM projects WHERE model_id IS NOT NULL AND model_id<>ALL($1::text[])", valid).Scan(&p.unavailable); err != nil {
		return err
	}
	for _, check := range []struct {
		label, query string
		maximum      int
		validate     func([]byte) error
	}{
		{"Run", liveRunModelsSQL, 2 * resolved.MaxWorkflowSnapshotBytes, func(data []byte) error {
			workflow, err := resolved.DecodeResolvedWorkflowSnapshot(data)
			if err != nil {
				return err
			}
			return p.models.ValidateWorkflow(workflow)
		}},
		{"Audit", liveAuditModelsSQL, auditprofile.MaxAuditSnapshotBytes, func(data []byte) error {
			profile, err := auditprofile.DecodePinnedProgram(data)
			if err != nil {
				return err
			}
			return p.models.ValidateAudit(ctx, profile)
		}},
		{"Eval", liveBindingModelsSQL, evaldomain.MaxDocumentBytes, func(data []byte) error {
			binding, err := evalservice.DecodeBindingSnapshot(data)
			if err != nil {
				return err
			}
			if binding.Workflow != nil {
				return p.models.ValidateWorkflow(*binding.Workflow)
			}
			return p.models.ValidateAudit(ctx, *binding.Audit)
		}},
	} {
		var key, path string
		for {
			rows, err := tx.Query(ctx, check.query, key, path, check.maximum)
			if err != nil {
				return err
			}
			var data []byte
			before := p.checked
			_, err = pgx.ForEachRow(rows, []any{&key, &path, &data}, func() error {
				if err := ctx.Err(); err != nil {
					return err
				}
				if len(data) == 0 {
					return fmt.Errorf("%s execution snapshot is empty or oversized", check.label)
				}
				if err := check.validate(data); err != nil {
					return fmt.Errorf("required %s model dependencies are unavailable: %w", check.label, err)
				}
				p.checked++
				return nil
			})
			if err != nil {
				return err
			}
			if before == p.checked {
				break
			}
		}
	}
	settings, err := store.TransferModelAllocation(ctx, p.allocation, p.models.Inventory)
	if err != nil {
		return fmt.Errorf("replace model allocation: %w", err)
	}
	p.revision = settings.Revision
	return nil
}
