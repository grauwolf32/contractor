package auditservice

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/auditstoretest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/rundeletion"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
)

// A held real collection transaction is the cut immediately before COMMIT.
// The contender uses the ordinary Run deletion implementation, not a SQL stand-in.
func TestSharedPostgresAuditCollectionPilotCommitBoundary(t *testing.T) {
	for _, commit := range []bool{true, false} {
		name := "rollback"
		if commit {
			name = "commit"
		}
		t.Run(name, func(t *testing.T) {
			h := newCollectionPilotFixture(t)
			ctx := t.Context()
			before := h.logicalState(t, h.pool)
			stats := h.stats(t)
			cost := h.newEvidenceCost(t)
			deleter := rundeletion.New(h.pool, h.storage)
			assertCollectionPending(t, deleter.DeleteReleasedTerminalRun(ctx, "owner", *h.execution.RunID))
			h.unchanged(t, before)
			tx := h.begin(t)
			staged, changed, err := auditstoretest.NewTxStore(tx, h.storage).Collect(ctx, h.params)
			if err != nil || !changed {
				t.Fatalf("stage collection: %t %v", changed, err)
			}
			h.unchanged(t, before)
			if _, err := h.store.CollectionReceipt(ctx, h.execution.AuditID, h.execution.ExecutionID); !errors.Is(err, auditstore.ErrNotFound) {
				t.Fatalf("uncommitted receipt visible: %v", err)
			}
			waiter := h.begin(t)
			work, cancel := context.WithTimeout(ctx, 30*time.Second)
			done := make(chan struct{})
			var deletionErr error
			go func() {
				defer close(done)
				deletionErr = rundeletion.New(waiter, h.storage).DeleteReleasedTerminalRun(work, "owner", *h.execution.RunID)
				if deletionErr == nil {
					deletionErr = waiter.Commit(work)
				} else {
					_ = waiter.Rollback(context.Background())
				}
			}()
			t.Cleanup(func() { cancel(); <-done })
			h.waitBlocked(t, work, waiter, tx, done)
			h.unchanged(t, before)
			finishCollectionTx(t, tx, commit)
			<-done
			if commit {
				if deletionErr != nil {
					t.Fatal(deletionErr)
				}
			} else {
				assertCollectionPending(t, deletionErr)
				h.unchanged(t, before)
				h.assertPrepared(t)
				if _, err := h.runs.GetRun(ctx, *h.execution.RunID); err != nil {
					t.Fatal(err)
				}
				collector := h.importer(t, h.store)
				if changed, err := collector.Collect(ctx, h.params.Claim, h.snapshot, h.execution); err != nil || !changed {
					t.Fatalf("retry prepared import: %t %v", changed, err)
				}
				after := h.stats(t)
				if after.versions != stats.versions {
					t.Fatalf("retry created more versions: %d -> %d", stats.versions, after.versions)
				}
				h.assertCollected(t, h.params)
				h.assertCounters(t, stats, cost, 1)
				if err := deleter.DeleteReleasedTerminalRun(ctx, "owner", *h.execution.RunID); err != nil {
					t.Fatal(err)
				}
			}
			h.assertCollected(t, h.params)
			h.assertCounters(t, stats, cost, 2) // Collection and deletion each invalidate the Audit.
			if _, err := h.runs.GetRun(ctx, *h.execution.RunID); !errors.Is(err, runstore.ErrNotFound) {
				t.Fatalf("Run still readable: %v", err)
			}
			var tombstone bool
			if err := h.pool.QueryRow(ctx, `SELECT run_id=$2 AND run_deleted_at IS NOT NULL AND run_provenance->>'runId'=$2 FROM audit_executions WHERE execution_id=$1`, h.execution.ExecutionID, *h.execution.RunID).Scan(&tombstone); err != nil || !tombstone {
				t.Fatalf("missing Run provenance/tombstone: %t %v", tombstone, err)
			}
			h.assertPrepared(t) // Exact retained bytes remain readable after source purge.
			beforeReplay := h.logicalState(t, h.pool)
			// Discard the original COMMIT response. A fresh importer with the original
			// observation must reconcile before touching the now nonexistent source.
			collector := h.importer(t, h.store)
			if changed, err := collector.Collect(ctx, h.params.Claim, h.snapshot, h.execution); err != nil || changed {
				t.Fatalf("post-deletion lost-reply replay: %t %v", changed, err)
			}
			conflict := h.execution
			sequence := *conflict.TerminalRunSequence + 1
			conflict.TerminalRunSequence = &sequence
			if changed, err := collector.Collect(ctx, h.params.Claim, h.snapshot, conflict); changed || !errors.Is(err, auditstore.ErrConflict) {
				t.Fatalf("conflicting terminal observation: %t %v", changed, err)
			}
			replay, changed, err := h.store.Collect(ctx, h.params)
			if err != nil || changed || replay.ReceiptID != staged.ReceiptID {
				t.Fatalf("receipt identity after purge: %+v %t %v", replay, changed, err)
			}
			h.unchanged(t, beforeReplay)
		})
	}
}

func TestSharedPostgresAuditCollectionPilotConcurrentDelivery(t *testing.T) {
	for _, commit := range []bool{true, false} {
		name := "rollback"
		if commit {
			name = "commit"
		}
		t.Run(name, func(t *testing.T) {
			for _, conflict := range []bool{false, true} {
				name := "same-digest"
				if conflict {
					name = "conflicting-digest"
				}
				t.Run(name, func(t *testing.T) {
					h := newCollectionPilotFixture(t)
					before := h.logicalState(t, h.pool)
					stats, cost := h.stats(t), h.newEvidenceCost(t)
					tx := h.begin(t)
					if _, changed, err := auditstoretest.NewTxStore(tx, h.storage).Collect(t.Context(), h.params); err != nil || !changed {
						t.Fatalf("first collection: %t %v", changed, err)
					}
					second := h.params
					second.ReceiptID = "second-delivery-receipt"
					if conflict {
						var err error
						second.RequestDigest, err = contentdigest.CanonicalJSON("different terminal observation")
						if err != nil {
							t.Fatal(err)
						}
					}
					waiter := h.begin(t)
					work, cancel := context.WithTimeout(t.Context(), 30*time.Second)
					done := make(chan struct{})
					var receipt auditstore.CollectionReceipt
					var changed bool
					var collectErr error
					go func() {
						defer close(done)
						receipt, changed, collectErr = auditstoretest.NewTxStore(waiter, h.storage).Collect(work, second)
						if collectErr == nil {
							collectErr = waiter.Commit(work)
						} else {
							_ = waiter.Rollback(context.Background())
						}
					}()
					t.Cleanup(func() { cancel(); <-done })
					h.waitBlocked(t, work, waiter, tx, done)
					h.unchanged(t, before)
					finishCollectionTx(t, tx, commit)
					<-done
					winner := h.params
					if commit && conflict {
						if changed || !errors.Is(collectErr, auditstore.ErrConflict) {
							t.Fatalf("conflicting delivery: %t %v", changed, collectErr)
						}
					} else {
						// With no committed receipt, either well-formed store request can
						// win. The importer, not this store seam, derives its true digest.
						if !commit {
							winner = second
						}
						if collectErr != nil || changed == commit || receipt.ReceiptID != winner.ReceiptID {
							t.Fatalf("second delivery: %+v changed=%t err=%v", receipt, changed, collectErr)
						}
					}
					h.assertCollected(t, winner)
					h.assertCounters(t, stats, cost, 1)
					settled := h.logicalState(t, h.pool)
					if _, changed, err := h.store.Collect(t.Context(), winner); err != nil || changed {
						t.Fatalf("settled replay: %t %v", changed, err)
					}
					h.unchanged(t, settled)
				})
			}
		})
	}
}

func TestSharedPostgresAuditCollectionPilotIncompleteBatch(t *testing.T) {
	h := newCollectionPilotFixture(t)
	before := h.logicalState(t, h.pool)
	stats, cost := h.stats(t), h.newEvidenceCost(t)
	incomplete := h.params
	incomplete.Tasks = incomplete.Tasks[:1]
	if _, changed, err := h.store.Collect(t.Context(), incomplete); changed || !errors.Is(err, auditstore.ErrPrecondition) {
		t.Fatalf("partial membership: %t %v", changed, err)
	}
	h.unchanged(t, before)
	if _, changed, err := h.store.Collect(t.Context(), h.params); err != nil || !changed {
		t.Fatalf("complete membership: %t %v", changed, err)
	}
	h.assertCollected(t, h.params)
	h.assertCounters(t, stats, cost, 1)
}

func finishCollectionTx(t *testing.T, tx pgx.Tx, commit bool) {
	t.Helper()
	var err error
	if commit {
		err = tx.Commit(t.Context())
	} else {
		err = tx.Rollback(t.Context())
	}
	if err != nil {
		t.Fatal(err)
	}
}

func assertCollectionPending(t *testing.T, err error) {
	t.Helper()
	var gate *rundeletion.NotDeletableError
	if !errors.As(err, &gate) || gate.Reason != rundeletion.AuditCollectionPending {
		t.Fatalf("deletion must await collection: %v", err)
	}
}

type collectionPilotStats struct{ revision, sequence, bytes, versions int64 }

func (h *collectionPilotFixture) stats(t *testing.T) collectionPilotStats {
	t.Helper()
	var s collectionPilotStats
	if err := h.pool.QueryRow(t.Context(), `SELECT revision,next_event_sequence,retained_evidence_bytes,(SELECT count(*) FROM artifact_versions) FROM audits WHERE audit_id=$1`, h.execution.AuditID).Scan(&s.revision, &s.sequence, &s.bytes, &s.versions); err != nil {
		t.Fatal(err)
	}
	return s
}

func (h *collectionPilotFixture) newEvidenceCost(t *testing.T) int64 {
	t.Helper()
	var cost int64
	seen := map[string]bool{}
	for _, link := range h.params.Retained {
		ref, err := json.Marshal(link.Artifact.Ref)
		if err != nil {
			t.Fatal(err)
		}
		if seen[string(ref)] {
			continue
		}
		seen[string(ref)] = true
		var exists bool
		if err := h.pool.QueryRow(t.Context(), `SELECT EXISTS(SELECT 1 FROM audit_artifact_links WHERE audit_id=$1 AND artifact_scope='audit' AND artifact_ref=$2::jsonb)`, h.execution.AuditID, ref).Scan(&exists); err != nil {
			t.Fatal(err)
		}
		if !exists {
			cost += link.Artifact.SizeBytes
		}
	}
	if cost <= 0 {
		t.Fatal("fixture has no new evidence to charge")
	}
	return cost
}

func (h *collectionPilotFixture) assertCounters(t *testing.T, before collectionPilotStats, cost, revisions int64) {
	t.Helper()
	after := h.stats(t)
	if after.revision != before.revision+revisions || after.sequence != before.sequence+1 || after.bytes != before.bytes+cost {
		t.Fatalf("collection accounting: before=%+v after=%+v cost=%d revisions=%d", before, after, cost, revisions)
	}
	var events int
	if err := h.pool.QueryRow(t.Context(), `SELECT count(*) FROM audit_events WHERE audit_id=$1 AND kind='execution.collected' AND entity_id=$2`, h.execution.AuditID, h.execution.ExecutionID).Scan(&events); err != nil || events != 1 {
		t.Fatalf("collection events=%d err=%v", events, err)
	}
}

func (h *collectionPilotFixture) assertCollected(t *testing.T, want auditstore.CollectParams) {
	t.Helper()
	got, err := h.store.CollectionReceipt(t.Context(), h.execution.AuditID, h.execution.ExecutionID)
	if err != nil || got.ReceiptID != want.ReceiptID || got.RequestDigest != want.RequestDigest || got.Disposition != want.Disposition {
		t.Fatalf("collection receipt: %+v err=%v", got, err)
	}
	actualLinks, err := strictjson.Canonical(got.Retained)
	if err != nil {
		t.Fatal(err)
	}
	expectedLinks, err := strictjson.Canonical(want.Retained)
	if err != nil {
		t.Fatal(err)
	}
	if string(actualLinks) != string(expectedLinks) {
		t.Fatalf("retained receipt descriptors changed: %s != %s", actualLinks, expectedLinks)
	}
	// The receipt's source projection persists exact identity/digest; complete
	// media type and size metadata belongs to its retained descriptors.
	if got.SourceOutput == nil || !got.SourceOutput.Ref.SameExact(want.SourceOutput.Ref) || got.SourceOutput.Digest != want.SourceOutput.Digest {
		t.Fatal("source identity changed")
	}
	for _, task := range want.Tasks {
		ref, err := json.Marshal(task.Result.Ref)
		if err != nil {
			t.Fatal(err)
		}
		result, err := json.Marshal(task.Result)
		if err != nil {
			t.Fatal(err)
		}
		var valid bool
		if err := h.pool.QueryRow(t.Context(), `SELECT state='settled' AND result_ref=$2::jsonb AND result_digest=$3 AND collection_disposition='accepted-result' FROM audit_execution_items WHERE execution_item_id=$1`, task.ExecutionItemID, ref, task.Result.Digest).Scan(&valid); err != nil || !valid {
			t.Fatalf("member not settled with exact result: %s %v", task.ExecutionItemID, err)
		}
		if err := h.pool.QueryRow(t.Context(), `SELECT state='settled' AND result::jsonb=$2::jsonb AND attempts=1 FROM audit_tasks WHERE task_id=$1`, task.TaskID, result).Scan(&valid); err != nil || !valid {
			t.Fatalf("Task not settled with exact result: %s %v", task.TaskID, err)
		}
	}
	for _, link := range want.Retained {
		ref, err := json.Marshal(link.Artifact.Ref)
		if err != nil {
			t.Fatal(err)
		}
		var valid bool
		if err := h.pool.QueryRow(t.Context(), `SELECT artifact_ref=$3::jsonb AND artifact_digest=$4 FROM audit_artifact_links WHERE audit_id=$1 AND logical_key=$2`, h.execution.AuditID, link.LogicalKey, ref, link.Artifact.Digest).Scan(&valid); err != nil || !valid {
			t.Fatalf("retained link missing: %s %v", link.LogicalKey, err)
		}
	}
}
