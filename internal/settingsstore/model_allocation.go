package settingsstore

import (
	"context"
	"maps"
	"math"
	"strconv"
)

// ModelAllocation is an explicit complete replacement for an initialized
// installation. The existing independent tool limit is never transferred.
type ModelAllocation struct {
	ExpectedRevision string      `json:"expectedRevision" strictjson:"required"`
	CatalogDigest    string      `json:"catalogDigest" strictjson:"required"`
	ModelLimits      ModelLimits `json:"modelLimits" strictjson:"required"`
}

func (p ModelAllocation) Validate(target ModelInventory) error {
	rev, err := strconv.ParseUint(p.ExpectedRevision, 10, 64)
	if err != nil || rev == 0 || strconv.FormatUint(rev, 10) != p.ExpectedRevision ||
		p.CatalogDigest != target.Digest || !p.ModelLimits.Valid() || !p.ModelLimits.SameProfiles(target.Defaults) {
		return ErrInvalid
	}
	return nil
}

// TransferModelAllocation runs inside the offline transaction. An exact
// retry after a lost commit reply at expected+1 must not write twice.
func (s *PostgresTxStore) TransferModelAllocation(ctx context.Context, plan ModelAllocation, target ModelInventory) (SchedulerSettings, error) {
	if err := plan.Validate(target); err != nil {
		return SchedulerSettings{}, err
	}
	old, err := s.LockSchedulerSettings(ctx)
	if err != nil {
		return SchedulerSettings{}, err
	}
	expected, _ := strconv.ParseUint(plan.ExpectedRevision, 10, 64)
	same := old.CatalogDigest == target.Digest && maps.Equal(old.ModelLimits, plan.ModelLimits)
	if old.Revision != expected {
		if expected < math.MaxUint64 && old.Revision == expected+1 && same {
			return old, nil
		}
		return SchedulerSettings{}, ErrPrecondition
	}
	if same {
		return old, nil
	}
	return scanSchedulerSettings(s.tx.QueryRow(ctx, `UPDATE scheduler_settings
 SET model_limits=$1, catalog_digest=$2, catalog_bound=true, revision=revision+1,
     updated_at=greatest(clock_timestamp(),updated_at+interval '1 microsecond')
 WHERE singleton AND catalog_bound AND revision=$3::numeric
 RETURNING model_limits,catalog_digest,max_concurrent_tool_runs,revision::text,updated_at`, plan.ModelLimits, target.Digest, plan.ExpectedRevision))
}
