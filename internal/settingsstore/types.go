// Package settingsstore persists Contractor's narrow, deployment-wide
// settings resources. It intentionally does not expose a generic key/value or
// JSON settings bag.
package settingsstore

import (
	"errors"
	"time"

	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

const (
	MinimumConcurrentRuns = 1
	MaximumConcurrentRuns = 32
	// The model-free lane pool has its own setting with the same range
	// (LIM-OPS-34).
	MinimumConcurrentToolRuns = 1
	MaximumConcurrentToolRuns = 32
	// MaximumLanes bounds the lanes of both Scheduler pools together.
	MaximumLanes = MaximumConcurrentRuns + MaximumConcurrentToolRuns
)

var (
	ErrInvalid      = apierror.New(apierror.InvalidRequest, "Scheduler settings request is invalid")
	ErrPrecondition = apierror.New(apierror.PreconditionFailed, "Scheduler settings revision precondition failed")
	ErrInvariant    = errors.New("Scheduler settings storage invariant failed")
)

// CatalogFreeDigest is sha256("contractor:catalog-free:v1"). The reserved
// shared profile is legal only with this distinct inventory identity.
const CatalogFreeDigest = "sha256:3118e25af6483bcdd3cf7e932c5e68f9c369bdfe13f44047402f8ce2435956e1"

type ModelLimits map[string]int

func (limits ModelLimits) Valid() bool {
	if len(limits) < 1 || len(limits) > 32 {
		return false
	}
	for id, n := range limits {
		if !(modelIDPattern.MatchString(id) || id == "*" && len(limits) == 1) || !validConcurrentRuns(n) {
			return false
		}
	}
	return true
}

func (limits ModelLimits) SameProfiles(other ModelLimits) bool {
	if len(limits) != len(other) {
		return false
	}
	for id := range limits {
		if _, ok := other[id]; !ok {
			return false
		}
	}
	return true
}

// Lanes bounds the pool even when many profiles share the deployment.
// The supervisor supplies actual occupancy while draining. Audit windows use nil.
func (limits ModelLimits) Lanes(used map[string]int) int {
	total := 0
	for id, n := range limits {
		total += max(n, used[id])
	}
	return min(total, MaximumConcurrentRuns)
}

type SchedulerSettings struct {
	ModelLimits           ModelLimits
	CatalogDigest         string
	MaxConcurrentToolRuns int
	Revision              uint64
	UpdatedAt             time.Time
}

func (v SchedulerSettings) Valid() bool {
	_, shared := v.ModelLimits["*"]
	return v.ModelLimits.Valid() && contentdigest.Valid(v.CatalogDigest) && shared == (v.CatalogDigest == CatalogFreeDigest) && validConcurrentToolRuns(v.MaxConcurrentToolRuns) && v.Revision != 0 && !v.UpdatedAt.IsZero()
}

type UpdateSchedulerSettingsParams struct {
	ModelLimits           ModelLimits
	MaxConcurrentToolRuns int
	ExpectedRevision      uint64
	CatalogDigest         string
}

// ModelInventory is one immutable, validated deployment catalog. Only a
// catalog-free installation shares every alias under the reserved key.
type ModelInventory struct {
	Digest   string
	Defaults ModelLimits
	Aliases  map[string]string
}

func (inventory ModelInventory) Profile(alias string) string {
	if alias == "" {
		return ""
	}
	if inventory.Digest == CatalogFreeDigest {
		return "*"
	}
	return inventory.Aliases[alias]
}

// CapacityObservation is a single volatile Scheduler sample. It has no
// independent persistence or effect on the Operations paging cursor.
type CapacityObservation struct {
	Revision      string                      `json:"revision"`
	CatalogDigest string                      `json:"catalogDigest"`
	ObservedAt    time.Time                   `json:"observedAt"`
	Profiles      map[string]ProfileOccupancy `json:"profiles"`
	ToolLanes     int                         `json:"toolLanes"`
}
type ProfileOccupancy struct {
	Occupied     int    `json:"occupied"`
	BlockedRunID string `json:"blockedRunId,omitempty"`
}
