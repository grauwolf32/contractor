//go:build e2e

package e2e

import (
	"maps"
	"net/url"
	"os"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"
)

// Compare the raw scope (including every hidden binding and revision) with both
// paged API orders and the version history. Refs for a binding are oldest first.
func assertProjectInventory(t *testing.T, h *findingsHarness, project string, refs ...artifactRef) {
	t.Helper()
	current := map[string]string{}
	versions := map[string]map[string]bool{}
	for _, ref := range refs {
		key := ref.Namespace + "/" + ref.Name
		if ref.Revision == nil || versions[key][*ref.Revision] {
			t.Fatalf("expected a distinct exact revision of %s", key)
		}
		if versions[key] == nil {
			versions[key] = map[string]bool{}
		}
		versions[key][*ref.Revision] = true
		current[key] = *ref.Revision
	}
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	var bindings, revisions, selectedBackend int
	backend := os.Getenv("CONTRACTOR_ARTIFACT_BLOB_BACKEND")
	if err := pool.QueryRow(h.ctx, `
SELECT (SELECT count(*) FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$1),
       count(*), count(*) FILTER(WHERE b.backend=$2)
FROM artifact_binding_revisions r
JOIN artifact_versions v USING(version_id)
JOIN artifact_blobs b ON b.sha256=v.blob_sha256
WHERE r.scope_kind='project' AND r.scope_id=$1`, project, backend).Scan(&bindings, &revisions, &selectedBackend); err != nil {
		t.Fatal(err)
	}
	if bindings != len(current) || revisions != len(refs) || ((backend == "postgresql" || backend == "filesystem") && selectedBackend == 0) {
		t.Fatalf("Project has %d bindings, %d revisions (%d on selected backend), want %d and %d", bindings, revisions, selectedBackend, len(current), len(refs))
	}
	base := h.baseURL + "/v1/projects/" + project + "/artifacts"
	walk := func(path string, limit int, visit func(string, string)) {
		t.Helper()
		cursor := ""
		for range len(refs) + 1 {
			var page struct {
				Items []struct{ Artifact artifactRef }
				Page  struct{ NextCursor *string }
			}
			endpoint := path
			if cursor != "" {
				endpoint += "&cursor=" + url.QueryEscape(cursor)
			}
			auditProgramGET(t, h.client, endpoint, &page)
			if len(page.Items) == 0 || len(page.Items) > limit {
				t.Fatalf("invalid page length: %d", len(page.Items))
			}
			for _, item := range page.Items {
				r := item.Artifact
				if r.Revision == nil {
					t.Fatal("unversioned material")
				}
				visit(r.Namespace+"/"+r.Name, *r.Revision)
			}
			if page.Page.NextCursor == nil {
				return
			}
			cursor = *page.Page.NextCursor
		}
		t.Fatal("material page did not terminate")
	}
	for _, order := range []string{"", "&order=material"} {
		missing := maps.Clone(current)
		walk(base+"?limit=2"+order, 2, func(key, revision string) {
			if want, ok := missing[key]; !ok || revision != want {
				t.Fatalf("unexpected material %s at %s", key, revision)
			}
			delete(missing, key)
		})
		if len(missing) != 0 {
			t.Fatalf("missing materials: %v", missing)
		}
	}
	for key, expected := range versions {
		walk(base+"/"+key+"/versions?limit=1", 1, func(address, revision string) {
			if key != address || !expected[revision] {
				t.Fatalf("unexpected revision %s at %s", revision, address)
			}
			delete(expected, revision)
		})
		if len(expected) != 0 {
			t.Fatalf("missing revisions for %s: %v", key, expected)
		}
	}
}
