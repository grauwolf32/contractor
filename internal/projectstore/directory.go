package projectstore

import (
	"context"
	"time"
)

// DirectoryEntry is a name and a timestamp, without Project configuration.
type DirectoryEntry struct {
	Name    string
	Updated time.Time
}

// Directory searches before limiting. A non-empty projectID restricts even
// an exact name search to the Project of the calling Run.
func (s *PostgresStore) Directory(ctx context.Context, owner, projectID, query string, limit int) ([]DirectoryEntry, error) {
	if owner == "" || limit < 1 || limit > 100 {
		return nil, ErrInvalid
	}
	rows, err := s.db.Query(ctx, `SELECT name,updated_at FROM projects
 WHERE owner_id=$1 AND ($2::text='' OR project_id=$2)
   AND kind='project' AND lifecycle_state='active'
   AND NOT contractor_managed_eval_project(owner_id,project_id)
   AND strpos(lower(name),lower($3))>0
 ORDER BY updated_at DESC, project_id DESC LIMIT $4`, owner, projectID, query, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []DirectoryEntry
	for rows.Next() {
		var entry DirectoryEntry
		if err := rows.Scan(&entry.Name, &entry.Updated); err != nil {
			return nil, err
		}
		out = append(out, entry)
	}
	return out, rows.Err()
}
