package evalstore

import (
	"context"

	"github.com/grauwolf32/contractor/internal/evaldomain"
)

type InventoryPage struct {
	Revision int64
	Complete bool
	Items    []InventoryEntry
	Gaps     []string
	HasMore  bool
	LastKey  string
}

func (s *Store) InventoryPage(ctx context.Context, owner, id, member, after string, limit int, revision *int64) (InventoryPage, error) {
	out := InventoryPage{Items: []InventoryEntry{}, Gaps: []string{}}
	afterChild, err := inventoryChildAfter(after)
	if err != nil {
		return out, err
	}
	var kind string
	var parentID, state, project *string
	var available, closed bool
	var unresolved, deleted bool
	err = s.db.QueryRow(ctx, inventoryPageMemberSQL, owner, id, member).Scan(&out.Revision, &kind, &parentID, &state, &available, &closed, &project, &unresolved, &deleted)
	if err != nil {
		return out, normalize(err)
	}
	if revision != nil && *revision != out.Revision {
		return out, evaldomain.Failure("eval_view_changed")
	}
	if parentID == nil {
		out.Gaps = append(out.Gaps, "Member execution is not confirmed.")
		return out, nil
	}
	parent, complete, gaps := inventoryParent(kind, *parentID, state, project, available, closed)
	out.Complete, out.Gaps = complete && !unresolved && !deleted, gaps
	if unresolved {
		out.Gaps = append(out.Gaps, "Child dispatch or collection remains unresolved.")
	}
	if deleted {
		out.Gaps = append(out.Gaps, "Owned child executions are unavailable.")
	}
	if after == "" {
		out.Items = append(out.Items, parent)
		out.LastKey = "0"
	}
	if kind != "audit" || !available {
		return out, nil
	}
	rows, err := s.db.Query(ctx, inventoryPageAuditExecutionsSQL, owner, *parentID, afterChild, limit-len(out.Items)+1)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		if len(out.Items) == limit {
			out.HasMore = true
			break
		}
		child, _, err := inventoryChild(rows, parent.Execution)
		if err != nil {
			return out, err
		}
		out.Items = append(out.Items, child)
		out.LastKey = "1" + child.IntentID
	}
	return out, rows.Err()
}

// inventoryChildAfter returns the execution ID after which a page's child
// entries continue. A page key is "0" for the parent entry and "1" followed
// by the execution ID for a child entry, so the parent sorts first; an empty
// key starts at the parent. Before the first child the result is empty,
// which every execution ID follows. Any other key is invalid.
func inventoryChildAfter(after string) (string, error) {
	switch {
	case after == "" || after == "0":
		return "", nil
	case len(after) > 1 && after[0] == '1':
		return after[1:], nil
	}
	return "", evaldomain.Failure("eval_invalid")
}
