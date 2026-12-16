package runstore

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"

	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

func checkpointPartsScenario(t *testing.T, cipher InputCipher, cases []byte) {
	modes := []string{"reuse", "rebase"}
	if cases != nil {
		modes = modes[:1]
	}
	for _, tc := range modes {
		t.Run(tc, func(t *testing.T) {
			ctx := t.Context()
			pool := isolatedRunStorePool(t, ctx)
			storage := artifactpgtest.NewStorage()
			store := NewPostgresStore(pool, storage).WithInputCipher(cipher)
			const run = "parts-run"
			createTestRun(t, ctx, store, run)
			if _, err := admitTestRun(ctx, store, run); err != nil {
				t.Fatal(err)
			}
			storeTestRunInput(t, ctx, pool, run, "source")
			if _, err := store.ClaimRunnableRun(ctx, "claim-parts", time.Hour, nil, resolved.LaneClassModel); err != nil {
				t.Fatal(err)
			}
			deadline := time.Now().UTC().Truncate(time.Microsecond).Add(time.Hour)
			first := checkpointEnvelope{Version: 1, Run: run, Source: "first", Template: "author", Model: "model", Invocation: "logical", SDK: "logical", Session: "adk-session-01234567890123456789012345678901", Question: "Format?", Operation: 1, ModelCalls: 1, ToolCalls: 1, TotalTokens: 12, Events: []json.RawMessage{
				json.RawMessage(`{"id":"start","invocation_id":"logical","author":"user","content":{"role":"user","parts":[{"text":"report"}]}}`),
				json.RawMessage(`{"id":"question","invocation_id":"logical","author":"contractor_worker","content":{"role":"model","parts":[{"function_call":{"id":"ask-1","name":"ask_human","args":{"question":"Format?"}}}]},"long_running_tool_ids":["ask-1"]}`),
			}}
			first.Events[0] = json.RawMessage(strings.Replace(string(first.Events[0]), "report", strings.Repeat("x", 128<<10), 1))
			abort := errors.New("rollback requested")
			commit := func(e checkpointEnvelope, rollback bool) (contracts.ArtifactRef, error) {
				t.Helper()
				var ref contracts.ArtifactRef
				err := pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
					s := NewPostgresTxStore(tx, storage)
					if _, err := s.LockRunState(ctx, run, RunRunning); err != nil {
						return err
					}
					r, err := s.GetRun(ctx, run)
					if err != nil {
						return err
					}
					raw, err := json.Marshal(e)
					if err != nil {
						return err
					}
					value, err := decodeCheckpoint(raw, run, e.Source)
					if err != nil {
						return err
					}
					result, err := s.commitUpload(ctx, r, value, "allocation-"+e.Source, deadline, raw, e.Source == "first", cipher)
					if err != nil {
						return err
					}
					ref = result.Ref
					if rollback {
						return abort
					}
					return nil
				})
				return ref, err
			}
			read := func() (WorkerCheckpointHold, checkpointEnvelope) {
				t.Helper()
				r, err := store.GetRun(ctx, run)
				if err != nil || r.WorkerCheckpoint == nil {
					t.Fatal("missing holder", err)
				}
				_, body, err := store.openCheckpoint(ctx, run, *r.WorkerCheckpoint)
				if err != nil {
					t.Fatal(err)
				}
				return *r.WorkerCheckpoint, body
			}
			assertHold := func(ref contracts.ArtifactRef, n int) {
				t.Helper()
				var count int
				var closed bool
				if err := pool.QueryRow(ctx, `SELECT hold_count,closed_at IS NOT NULL FROM artifact_binding_revisions
   WHERE scope_id=$1 AND namespace='checkpoints' AND name=$2 AND revision=$3 AND temporary`, run, ref.Name, *ref.Revision).Scan(&count, &closed); err != nil || count != n || closed != (n == 0) {
					t.Fatalf("expected %d holds, got %d closed %t err %v", n, count, closed, err)
				}
			}
			root, err := commit(first, false)
			if err != nil {
				t.Fatal(err)
			}
			hold, base := read()
			if len(base.parts) != 1 || !root.SameExact(hold.Artifact) {
				t.Fatal("invalid first manifest")
			}
			part := base.parts[0]
			assertHold(part.Artifact, 1)
			// The process test drives both real stage edges. Start this transaction
			// fixture with the first answer already accepted by the owner.
			now := deadline.Add(-time.Hour)
			active := now.Add(5 * time.Minute)
			d := decision{owner: "user-1", run: run, id: "reply-1", key: cipher.KeyID(), expires: deadline, remaining: 300000000, answered: &now, body: inputBody{Form: resolved.HumanInputForm{Question: first.Question, Options: []string{"both", "markdown"}, TimeoutSeconds: 3600}, Choice: "both"}}
			sealed, err := d.seal(cipher)
			if err != nil {
				t.Fatal(err)
			}
			hold.Phase, hold.Holder = "resume", "middle"
			pins, _ := json.Marshal(hold)
			if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=$2,input_stage_id=$3,input_expires_at=$4,input_answered_at=$5,
 input_active_until=$6,input_key_id=$7,input_remaining_us=$8,input_body=$9 WHERE run_id=$1`, run, pins, d.id, d.expires, now, active, d.key, d.remaining, sealed); err != nil {
				t.Fatal(err)
			}
			second := first
			second.Source = "middle"
			second.Question = "Appendix?"
			second.ModelCalls, second.Operation, second.ToolCalls, second.TotalTokens = 2, 2, 2, 24
			second.CoveredReply, second.Prefix = d.id, &part
			second.Events = []json.RawMessage{
				json.RawMessage(`{"id":"answer-reply-1","invocation_id":"logical","author":"user","content":{"role":"user","parts":[{"function_response":{"name":"ask_human","id":"ask-1","response":{"choice":"both","operationId":1}}}]}}`),
				json.RawMessage(`{"id":"second","invocation_id":"logical","author":"contractor_worker","content":{"role":"model","parts":[{"function_call":{"id":"ask-2","name":"ask_human","args":{"question":"Appendix?"}}}]},"long_running_tool_ids":["ask-2"]}`),
			}
			for _, damage := range []string{"foreign", "digest", "count", "reply", "size", "duplicate", "oversized", "combined-size", "combined-events"} {
				changed := second
				prefix := part
				changed.Prefix = &prefix
				changed.Events = append([]json.RawMessage(nil), second.Events...)
				switch damage {
				case "foreign":
					prefix.Artifact.Name = "events-foreign"
				case "digest":
					prefix.Digest = strings.Repeat("a", 64)
				case "count":
					prefix.Count++
				case "reply":
					changed.CoveredReply = "foreign"
				case "size":
					prefix.Size++
				case "duplicate":
					changed.Events[1] = base.Events[0]
				case "combined-size", "combined-events":
					count, text := 1, strings.Repeat("x", MaxCheckpointBytes-(64<<10))
					if damage == "combined-events" {
						count, text = 509, "x"
					}
					for i := 0; i < count; i++ {
						changed.Events = append(changed.Events, json.RawMessage(fmt.Sprintf(`{"id":"more-%d","invocation_id":"logical","author":"contractor_worker","content":{"role":"model","parts":[{"text":%q}]}}`, i, text)))
					}
					raw, err := json.Marshal(changed)
					if err != nil {
						t.Fatal(err)
					}
					if _, err := decodeCheckpoint(raw, run, changed.Source); err != nil {
						t.Fatal("suffix alone must fit", err)
					}
				case "oversized":
					changed.Question = strings.Repeat("x", MaxCheckpointBytes)
				}
				if _, err := commit(changed, false); !errors.Is(err, ErrInvalid) {
					t.Fatalf("accepted %s or wrong error %v", damage, err)
				}
			}
			if tc == "rebase" {
				second.Prefix = nil
				second.Events = append(append([]json.RawMessage(nil), base.Events...), second.Events...)
				second.Events[0] = json.RawMessage(strings.Replace(string(second.Events[0]), "xxxx", "yyyy", 1))
			}
			if _, err := commit(second, true); !errors.Is(err, abort) {
				t.Fatal("rollback", err)
			}
			assertHold(root, 1)
			assertHold(part.Artifact, 1)
			old, _ := read()
			if !old.Artifact.SameExact(root) {
				t.Fatal("lost prior revision")
			}
			next, err := commit(second, false)
			if err != nil {
				t.Fatal(err)
			}
			replay, err := commit(second, false)
			if err != nil || !replay.SameExact(next) {
				t.Fatal("replay", err)
			}
			changed := second
			changed.TotalTokens++
			if _, err := commit(changed, false); !errors.Is(err, ErrConflict) {
				t.Fatal("changed replay", err)
			}
			hold, full := read()
			if len(full.Events) != 4 || hold.DeadlineUS != active.UnixMicro() || hold.Artifact.SameExact(root) {
				t.Fatal("lost history or extended deadline")
			}
			assertHold(root, 0)
			assertHold(hold.Artifact, 1)
			if tc == "reuse" {
				if len(hold.Parts) != 2 || !hold.Parts[0].SameExact(part.Artifact) {
					t.Fatal("prefix duplicated")
				}
				assertHold(part.Artifact, 1)
				if cases != nil {
					testSharedCheckpointParts(t, store, hold, full, cases)
				}
				reversed := hold
				reversed.Parts = []contracts.ArtifactRef{hold.Parts[1], hold.Parts[0]}
				if _, _, err := store.openCheckpoint(ctx, run, reversed); err == nil {
					t.Fatal("reordered parts")
				}
			} else {
				if len(hold.Parts) != 1 {
					t.Fatal("unexpected prefix in rebase")
				}
				assertHold(part.Artifact, 0)
			}
			assertHold(hold.Parts[len(hold.Parts)-1], 1)
			if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=NULL WHERE run_id=$1`, run); err != nil {
				t.Fatal(err)
			}
			for _, part := range hold.Parts {
				assertHold(part, 0)
			}
			assertHold(hold.Artifact, 0)
		})
	}
}

// Both consumers apply the same changes to a valid two-part checkpoint.
// Actual revisions, authenticated bytes and lengths come from the store.
func testSharedCheckpointParts(t *testing.T, store *PostgresStore, hold WorkerCheckpointHold, full checkpointEnvelope, data []byte) {
	t.Helper()
	var cases []struct {
		Name    string
		Order   []int
		First   json.RawMessage
		Version int
		Valid   bool
	}

	if err := json.Unmarshal(data, &cases); err != nil || len(cases) == 0 {
		t.Fatal("missing part cases", err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			m := checkpointManifest{Header: full}
			m.Header.Events = nil
			if c.Version != 0 {
				m.Header.Version = c.Version
			}
			for _, index := range c.Order {
				part := full.parts[index]
				part.Artifact = part.Artifact.Clone()
				m.Parts = append(m.Parts, part)
			}
			if c.First != nil {
				if err := json.Unmarshal(c.First, &m.Parts[0]); err != nil {
					t.Fatal(err)
				}
			}
			raw, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			body, _, err := store.openParts(t.Context(), full.Run, hold, raw)
			if err == nil {
				_, err = decodeCheckpoint(body, full.Run, hold.Source)
			}
			if (err == nil) != c.Valid {
				t.Fatalf("expected valid=%v, got %v", c.Valid, err)
			}
		})
	}
}
