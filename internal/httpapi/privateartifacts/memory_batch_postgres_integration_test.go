//go:build integration

package privateartifacts

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/memory"
)

// Exercise the Python Memory reader, native payload stream and PostgreSQL
// prefix selection together, including the first binding over quota.
func TestPostgresMemoryUsesOneBoundedRead(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	pool := isolatedPrivateArtifactPool(t, ctx)
	createPrivateArtifactRun(t, ctx, pool, "run-a")
	repo := artifactpgtest.NewStorage().Repository(pool)
	store, err := artifacts.NewService(repo).Run("run-a")
	if err != nil {
		t.Fatal(err)
	}
	var batches, other atomic.Int32
	harness := newCrossLanguageHarness(t, repo, func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == pb.Artifact_ReadPrefixBatch_FullMethodName {
				batches.Add(1)
			} else {
				other.Add(1)
			}
			next.ServeHTTP(w, r)
		})
	})
	write := func(namespace, name string, payload []byte) {
		t.Helper()
		if _, err := store.Write(ctx, artifacts.ArtifactRef{Namespace: namespace, Name: name}, artifacts.Payload{MediaType: memory.MediaType, Data: payload}, nil); err != nil {
			t.Fatal(err)
		}
	}
	write("builder", "ordinary", []byte("ignored"))
	write("elsewhere", "memory.unrelated", []byte("ignored"))
	probe := func(count int) {
		t.Helper()
		batches.Store(0)
		result := harness.probe("--mode", "memory")
		if batches.Load() != 1 || other.Load() != 0 {
			t.Fatalf("calls: %d batches, %d other", batches.Load(), other.Load())
		}
		if count > memory.MaximumNotes {
			if result["error"] != "memory_unavailable" {
				t.Fatalf("overflow: %v", result)
			}
		} else if result["count"] != float64(count) {
			t.Fatalf("expected %d notes, got %v", count, result)
		}
	}
	probe(0)
	for i := 0; i <= memory.MaximumNotes; i++ {
		name := fmt.Sprintf("note_%03d", i)
		data, err := memory.Encode(memory.StoredNote{SchemaVersion: memory.SchemaVersion, Name: name, Content: strings.Repeat("x", memory.MaximumPayloadBytes-256), Tags: []string{"batch"}, Ordinal: uint64(i)})
		if err != nil {
			t.Fatal(err)
		}
		write("builder", memory.ArtifactNamePrefix+name, data)
		if i+1 >= memory.MaximumNotes {
			probe(i + 1)
		}
	}
}
