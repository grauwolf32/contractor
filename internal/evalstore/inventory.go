package evalstore

import (
	"context"

	"github.com/jackc/pgx/v5"

	"github.com/grauwolf32/contractor/internal/evaldomain"
)

type InventoryEntry struct {
	Execution *evaldomain.ExecutionRef `json:"execution"`
	Parent    *evaldomain.ExecutionRef `json:"parent"`
	Workflow  *string                  `json:"workflow"`
	Iteration *int                     `json:"iteration"`
	State     string                   `json:"state"`
	Available bool                     `json:"available"`
	IntentID  string                   `json:"intentId,omitempty"`
	ProjectID *string                  `json:"projectId,omitempty"`
}
type Inventory struct {
	Revision int64
	Complete bool
	Entries  []InventoryEntry
	Gaps     []string
}

// The full and paged inventories differ in order and gap detail only.
func inventoryParent(kind, id string, state, project *string, available, closed bool) (InventoryEntry, bool, []string) {
	entry := InventoryEntry{Execution: &evaldomain.ExecutionRef{Kind: kind, ID: id}, Available: available, State: evaldomain.ExecutionState(state), ProjectID: project}
	if !available {
		return entry, false, []string{"Parent execution was deleted or is unavailable."}
	}
	if !closed || (entry.State != "succeeded" && entry.State != "failed" && entry.State != "cancelled") {
		return entry, false, []string{"Parent execution inventory is still open."}
	}
	return entry, true, []string{}
}

func inventoryChild(row pgx.Row, parent *evaldomain.ExecutionRef) (InventoryEntry, string, error) {
	child := InventoryEntry{Parent: parent}
	var id, terminal, state *string
	var phase string
	if err := row.Scan(&child.IntentID, &id, &child.Workflow, &child.Iteration, &phase, &terminal, &state, &child.Available, &child.ProjectID); err != nil {
		return InventoryEntry{}, "", err
	}
	child.State = evaldomain.ExecutionState(state)
	if id != nil {
		child.Execution = &evaldomain.ExecutionRef{Kind: "run", ID: *id}
	} else if terminal != nil && *terminal == "submission-failed" {
		child.State = "not_submitted"
	}
	return child, phase, nil
}

// Inventory reads every authoritative association, independent of Audit item
// pagination or labels. The format bounds the collection to 1024 executions.
// An unresolved dispatch intent keeps its own identity without inventing a Run.
func (s *Store) Inventory(ctx context.Context, owner, id, member string) (Inventory, error) {
	out := Inventory{Entries: []InventoryEntry{}, Gaps: []string{}}
	var kind string
	var ref, state, projectID *string
	var available, closed bool
	err := s.db.QueryRow(ctx, inventoryMemberSQL, owner, id, member).Scan(&out.Revision, &kind, &ref, &state, &available, &closed, &projectID)
	if err != nil {
		return out, normalize(err)
	}
	if ref == nil {
		out.Gaps = append(out.Gaps, "Member execution is not confirmed.")
		return out, nil
	}
	entry, complete, gaps := inventoryParent(kind, *ref, state, projectID, available, closed)
	out.Entries = append(out.Entries, entry)
	out.Complete, out.Gaps = complete, gaps
	if kind != "audit" || !available {
		return out, nil
	}
	rows, err := s.db.Query(ctx, inventoryAuditExecutionsSQL, *ref, owner, evaldomain.MaxInventoryExecutions+1)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		child, phase, err := inventoryChild(rows, entry.Execution)
		if err != nil {
			return out, err
		}
		if phase != "collected" {
			out.Gaps = append(out.Gaps, "Child dispatch or collection is unresolved: "+child.IntentID)
			out.Complete = false
		}
		if child.Execution != nil && !child.Available {
			out.Gaps = append(out.Gaps, "Owned child Run was deleted: "+child.IntentID)
			out.Complete = false
		}
		if child.Execution == nil && child.State != "not_submitted" {
			out.Gaps = append(out.Gaps, "Child Run identity is unresolved: "+child.IntentID)
			out.Complete = false
		}
		out.Entries = append(out.Entries, child)
		if len(out.Entries) > evaldomain.MaxInventoryExecutions {
			out.Entries = out.Entries[:evaldomain.MaxInventoryExecutions]
			out.Complete = false
			out.Gaps = append(out.Gaps, "Execution inventory exceeds the managed collection bound.")
			break
		}
	}
	out.Gaps = evaldomain.BoundedGaps(out.Gaps)
	return out, rows.Err()
}
