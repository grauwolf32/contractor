package settingsstore

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/jackc/pgx/v5"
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

// StageModelAllocation supplies transaction-local input only to the cutover
// migration. The SQL compares the current revision under the migration lock.
func StageModelAllocation(plan *ModelAllocation) func(context.Context, pgx.Tx, string) error {
	return func(ctx context.Context, tx pgx.Tx, name string) error {
		if plan == nil || !strings.HasSuffix(name, "_model_capacity.sql") {
			return nil
		}
		data, err := json.Marshal(plan)
		if err != nil {
			return err
		}
		_, err = tx.Exec(ctx, "SELECT set_config('contractor.model_allocation',$1,true)", string(data))
		return err
	}
}
