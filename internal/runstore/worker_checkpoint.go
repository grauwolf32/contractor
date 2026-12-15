package runstore

import (
	"context"
	"encoding/json"
	"errors"
	"regexp"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

const MaxCheckpointBytes = 4 << 20
const CheckpointMediaType = "application/vnd.contractor.worker-checkpoint+json"

// WorkerCheckpointHold is private Run metadata. The encrypted events are only
// in ArtifactStore. An assignment never creates a second hold.
type WorkerCheckpointHold struct {
	Source     string                `json:"source"`
	Holder     string                `json:"holder"`
	Phase      string                `json:"phase"`
	Allocation string                `json:"allocation"`
	Invocation string                `json:"invocation"`
	Artifact   contracts.ArtifactRef `json:"artifact"`
	KeyID      string                `json:"keyId"`
	Digest     string                `json:"digest"`
	DeadlineUS int64                 `json:"deadlineUs"`
}

func (h WorkerCheckpointHold) valid(run string) bool {
	ref := contracts.CheckpointBinding(run, h.Source)
	return h.Artifact.ValidateExact() == nil && h.Artifact.Namespace == ref.Namespace && h.Artifact.Name == ref.Name &&
		contracts.ValidResourceID(h.Source) && contracts.ValidResourceID(h.Holder) && contracts.ValidResourceID(h.Allocation) && contracts.ValidBoundedOpaqueWorkerID(h.Invocation) &&
		len(h.KeyID) == 71 && len(h.Digest) == 71 && h.DeadlineUS > 0 &&
		((h.Phase == "uploaded" || h.Phase == "accepted") && h.Holder == h.Source || (h.Phase == "waiting" || h.Phase == "resume") && h.Holder != h.Source)
}

func (h WorkerCheckpointHold) aad(run string) []byte {
	data, _ := json.Marshal([]string{"worker-checkpoint-v1", run, h.Source, h.Allocation, h.Invocation, h.KeyID, h.Digest})
	return data
}

// CheckpointAssignment is built from the current allocation grant by the RPC
// owner. Every database effect independently checks durable allocation identity.
type CheckpointAssignment struct {
	Run, Stage, Allocation, Agent, Namespace string
	PlannerTimeout                           time.Duration
}

// One portable projection per event. Markers index the committed boundaries
// between SDK turns. The archive itself is rebuilt and checked on the receiver.
type compactBoundary struct {
	Offset    int     `json:"offset" strictjson:"required"`
	ID        string  `json:"id" strictjson:"required"`
	Timestamp float64 `json:"timestamp" strictjson:"required"`
	LastGroup int     `json:"lastGroup" strictjson:"required"`
}

type compactResume struct {
	Progress      reporting.WorkerCompactionProgress `json:"progress" strictjson:"required"`
	Markers       []compactBoundary                  `json:"markers" strictjson:"required"`
	Summary       string                             `json:"summary" strictjson:"required"`
	ArchiveDigest string                             `json:"archiveDigest" strictjson:"required"`
	LatestPrompt  int                                `json:"latestPrompt" strictjson:"required"`
	ModelBase     int                                `json:"modelBase" strictjson:"required"`
	ToolBase      int                                `json:"toolBase" strictjson:"required"`
}

var compactMarkerID = regexp.MustCompile("^contractor-compaction-[a-f0-9]{32}$")
var compactTurnID = regexp.MustCompile("^[a-f0-9]{32}$")
var archiveDigest = regexp.MustCompile("^[a-f0-9]{64}$")

func (e checkpointEnvelope) validWindows(policy contracts.ResolvedModelPolicy, management contracts.WorkerContextManagement) bool {
	model, tool := e.ModelCalls, e.ToolCalls
	if management.IsCompact() != (e.Compact != nil) {
		return false
	}
	if c := e.Compact; c != nil {
		if management.WorkerCompaction == nil || management.IncludeReasoning || len(c.Markers) > management.MaxCompactions {
			return false
		}
		model -= c.ModelBase
		tool -= c.ToolBase
	}
	return model > 0 && model < policy.MaxModelCalls && tool > 0 && tool < policy.MaxToolCalls && e.TotalTokens < policy.MaxTotalTokens
}

type checkpointEnvelope struct {
	Version     int               `json:"version"`
	Run         string            `json:"runId"`
	Source      string            `json:"source"`
	Template    string            `json:"templateDigest"`
	Model       string            `json:"modelDigest"`
	Invocation  string            `json:"invocationId"`
	SDK         string            `json:"sdkInvocationId"`
	Session     string            `json:"sessionId"`
	Question    string            `json:"question"`
	Operation   int               `json:"operationId"`
	ModelCalls  int               `json:"modelCalls"`
	ToolCalls   int               `json:"toolCalls"`
	TotalTokens int               `json:"totalTokens"`
	Events      []json.RawMessage `json:"events"`
	Compact     *compactResume    `json:"compact,omitempty"`
}

var checkpointSessionID = regexp.MustCompile("^adk-session-[0-9a-f]{32}$")

func decodeCheckpoint(data []byte, run, source string) (checkpointEnvelope, error) {
	var envelope checkpointEnvelope
	if len(data) > MaxCheckpointBytes || strictjson.DecodeNonNull(data, &envelope) != nil ||
		envelope.Version != 1 || envelope.Run != run || envelope.Source != source || !contracts.ValidBoundedOpaqueWorkerID(envelope.Invocation) ||
		!checkpointSessionID.MatchString(envelope.Session) ||
		len(envelope.Events) < 2 || len(envelope.Events) > 512 || envelope.Operation < 1 || envelope.Operation > envelope.ToolCalls ||
		envelope.ModelCalls < 1 || envelope.TotalTokens < 0 || len(envelope.Question) > 2048 || envelope.Question == "" {
		return checkpointEnvelope{}, ErrInvalid
	}
	// ADK owns message semantics. The service accepts only a bounded event
	// projection from this invocation, without State, credentials or side tables.
	ids := make(map[string]bool, len(envelope.Events))
	boundaries := make(map[int]bool)
	if c := envelope.Compact; c != nil {
		n := len(c.Markers)
		progress := c.Progress
		if progress.Validate() != nil || progress.InvocationID != envelope.Invocation || progress.Generation != uint64(n) ||
			progress.Failures != 0 || progress.SummaryBytes != uint64(len(c.Summary)) || len(c.Summary) > 24<<10 ||
			n+len(envelope.Events) > 512 || !archiveDigest.MatchString(c.ArchiveDigest) || c.LatestPrompt < 0 ||
			c.ModelBase < 0 || c.ToolBase < 0 || c.ModelBase >= envelope.ModelCalls || c.ToolBase >= envelope.ToolCalls ||
			(n == 0 && (progress.Phase != "idle" || len(c.Summary)+c.ModelBase+c.ToolBase != 0)) ||
			(n > 0 && (progress.Phase != "applied" || strings.TrimSpace(c.Summary) == "" || c.ModelBase < n)) {
			return checkpointEnvelope{}, ErrInvalid
		}
		offset, group := 0, 0
		for _, marker := range c.Markers {
			if marker.Offset <= offset || marker.Offset >= len(envelope.Events) || marker.LastGroup <= group || marker.LastGroup > marker.Offset || marker.Timestamp < 0 || !compactMarkerID.MatchString(marker.ID) || ids[marker.ID] {
				return checkpointEnvelope{}, ErrInvalid
			}
			offset, group = marker.Offset, marker.LastGroup
			ids[marker.ID], boundaries[offset] = true, true
		}
	}
	sdk := envelope.Invocation
	turns := map[string]bool{sdk: true}
	for index, raw := range envelope.Events {
		var event struct {
			ID         string  `json:"id"`
			Invocation string  `json:"invocation_id"`
			Author     string  `json:"author"`
			Timestamp  float64 `json:"timestamp"`
			Content    struct {
				Role  string            `json:"role"`
				Parts []json.RawMessage `json:"parts"`
			} `json:"content"`
			LongRunning []string `json:"long_running_tool_ids"`
		}
		if strictjson.DecodeNonNull(raw, &event) != nil || ids[event.ID] || !contracts.ValidBoundedOpaqueWorkerID(event.ID) ||
			(event.Author != "user" && event.Author != "contractor_worker") || len(event.Content.Parts) == 0 || len(event.LongRunning) > 1 {
			return checkpointEnvelope{}, ErrInvalid
		}
		if boundaries[index] {
			suffix, ok := strings.CutPrefix(event.Invocation, envelope.Invocation+"-turn-")
			if !ok || turns[event.Invocation] || !compactTurnID.MatchString(suffix) || event.Author != "user" {
				return checkpointEnvelope{}, ErrInvalid
			}
			sdk = event.Invocation
			turns[sdk] = true
		}
		if event.Invocation != sdk {
			return checkpointEnvelope{}, ErrInvalid
		}
		ids[event.ID] = true
	}
	if envelope.SDK != sdk {
		return checkpointEnvelope{}, ErrInvalid
	}
	return envelope, nil
}

func (s *PostgresStore) checkpointStage(ctx context.Context, a CheckpointAssignment) (resolved.ResolvedStage, time.Time, error) {
	var admitted time.Time
	var raw []byte
	err := s.db.QueryRow(ctx, checkpointAssignmentSQL, a.Run, a.Stage, a.Allocation, a.Agent, a.Namespace).Scan(&raw, &admitted)
	if errors.Is(err, pgx.ErrNoRows) {
		return resolved.ResolvedStage{}, time.Time{}, ErrInvalid
	}
	if err != nil {
		return resolved.ResolvedStage{}, time.Time{}, err
	}
	spec, err := resolved.DecodeResolvedStageSnapshot(raw)
	return spec, admitted, err
}

func (s *PostgresStore) CheckCheckpointWriter(ctx context.Context, a CheckpointAssignment) error {
	if s == nil || s.inputCipher == nil || s.inputCipher.KeyID() == "" {
		return ErrInputUnavailable
	}
	spec, _, err := s.checkpointStage(ctx, a)
	if err != nil {
		return err
	}
	if !spec.CanAskHuman() {
		return ErrInvalid
	}
	return nil
}

func (s *PostgresStore) WriteWorkerCheckpoint(ctx context.Context, a CheckpointAssignment, data []byte) (artifacts.WriteResult, error) {
	var result artifacts.WriteResult
	envelope, err := decodeCheckpoint(data, a.Run, a.Stage)
	if err != nil {
		return result, err
	}
	cipher := s.inputCipher
	if cipher == nil || cipher.KeyID() == "" {
		return result, ErrInputUnavailable
	}
	h := WorkerCheckpointHold{Phase: "uploaded", Source: a.Stage, Holder: a.Stage, Allocation: a.Allocation, Invocation: envelope.Invocation, KeyID: cipher.KeyID(), Digest: cipher.InputDigest(data)}
	sealed, err := cipher.SealCheckpoint(data, h.aad(a.Run))
	if err != nil {
		return result, ErrInputUnavailable
	}
	scope, err := artifacts.RunScope(a.Run)
	if err != nil {
		return result, err
	}
	err = pg.Within(ctx, s.db, pgx.TxOptions{}, func(tx pgx.Tx) error {
		store := NewPostgresTxStore(tx, s.storage)
		if _, err := store.LockRunState(ctx, a.Run, RunRunning); err != nil {
			return err
		}
		if _, err := store.LockStageState(ctx, a.Run, a.Stage, StageRunning); err != nil {
			return err
		}
		spec, admitted, err := store.checkpointStage(ctx, a)
		if err != nil {
			return err
		}
		agent := spec.Agents[a.Agent]
		model := spec.ExecutionConfig.Agents[a.Agent].ModelPolicy
		if !spec.CanAskHuman() || agent.Namespace != a.Namespace || envelope.Model != model.Ref.Digest || envelope.Template != agent.Template.Ref.Digest ||
			!envelope.validWindows(model, contracts.EffectiveContextManagement(agent.ContextManagement, agent.Template)) {
			return ErrInvalid
		}
		run, err := store.GetRun(ctx, a.Run)
		if err != nil {
			return err
		}
		workflow, err := resolved.DecodeResolvedWorkflowSnapshot(run.WorkflowSnapshot)
		if err != nil {
			return ErrInvalid
		}
		selection, err := spec.SelectQuestion()
		if err != nil {
			return ErrInvalid
		}
		wait := workflow.Stages[selection.Next]
		if wait.Operation == nil {
			return ErrInvalid
		}
		form, err := resolved.InputForm(wait.Operation.Arguments)
		form.Question = envelope.Question
		if err != nil || form.Validate() != nil {
			return ErrInvalid
		}
		repo := s.storage.Repository(tx)
		if old := run.WorkerCheckpoint; old != nil {
			if err := store.checkUploadDeadline(ctx, old.DeadlineUS); err != nil {
				return err
			}
			if old.Phase != "uploaded" || string(old.aad(a.Run)) != string(h.aad(a.Run)) {
				return ErrConflict
			}
			existing, err := repo.Metadata(ctx, scope, old.Artifact)
			if err != nil {
				return err
			}
			if !existing.Current || !existing.Frozen || !existing.Ref.SameExact(old.Artifact) {
				return ErrInvalid
			}
			result = artifacts.WriteResult{Ref: old.Artifact, BindingCreatedAt: existing.BindingCreatedAt, RevisionCreatedAt: existing.CreatedAt}
			return nil
		}
		if err := pg.LockAdvisory(ctx, tx, pg.NewAdvisoryKey("run-input-capacity")); err != nil {
			return err
		}
		var available bool
		if err := tx.QueryRow(ctx, checkpointCapacitySQL, run.OwnerID).Scan(&available); err != nil {
			return err
		}
		if !available {
			return ErrInputCapacity
		}
		h.DeadlineUS = admitted.Add(spec.StageTimeoutSeconds.Duration(a.PlannerTimeout)).UnixMicro()
		if err := store.checkUploadDeadline(ctx, h.DeadlineUS); err != nil {
			return err
		}
		ref := contracts.CheckpointBinding(a.Run, a.Stage)
		result, err = s.storage.TxRepository(tx).CreateTemporary(ctx, scope, ref, artifacts.Payload{MediaType: "application/octet-stream", Data: sealed})
		if err != nil {
			return err
		}
		h.Artifact = result.Ref.Clone()
		return store.saveCheckpointHold(ctx, a.Run, h)
	})
	if err != nil {
		return artifacts.WriteResult{}, err
	}
	result.MediaType = CheckpointMediaType
	result.Size = int64(len(data))
	return result, nil
}

func (s *PostgresTxStore) saveCheckpointHold(ctx context.Context, run string, h WorkerCheckpointHold) error {
	if !h.valid(run) {
		return ErrInvalid
	}
	data, err := json.Marshal(h)
	if err != nil {
		return err
	}
	tag, err := s.tx.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=$2 WHERE run_id=$1 AND state='running' AND scheduler_claim_id IS NOT NULL`, run, data)
	if err != nil {
		return err
	}
	if tag.RowsAffected() != 1 {
		return ErrConflict
	}
	return nil
}

func (s *PostgresStore) openCheckpoint(ctx context.Context, run string, h WorkerCheckpointHold) (artifacts.ReadResult, checkpointEnvelope, error) {
	var empty artifacts.ReadResult
	var absent checkpointEnvelope
	if s.inputCipher == nil || h.KeyID != s.inputCipher.KeyID() || !h.valid(run) {
		return empty, absent, ErrInputUnavailable
	}
	scope, err := artifacts.RunScope(run)
	if err != nil {
		return empty, absent, err
	}
	result, err := s.storage.Repository(s.db).Read(ctx, scope, h.Artifact)
	if err != nil {
		return empty, absent, err
	}
	if !result.Ref.SameExact(h.Artifact) || result.Payload.MediaType != "application/octet-stream" {
		return empty, absent, ErrInvalid
	}
	data, err := s.inputCipher.OpenCheckpoint(result.Payload.Data, h.aad(run))
	if err != nil || s.inputCipher.InputDigest(data) != h.Digest {
		return empty, absent, ErrInputUnavailable
	}
	envelope, err := decodeCheckpoint(data, run, h.Source)
	if err != nil || h.Invocation != envelope.Invocation {
		return empty, absent, ErrInvalid
	}
	result.Payload = artifacts.Payload{MediaType: CheckpointMediaType, Data: data}
	return result, envelope, nil
}

// The answer is attached to the authenticated delivery, never to the saved
// revision, AllocationSpec, prompt or public result.
func (s *PostgresStore) ReadWorkerCheckpoint(ctx context.Context, a CheckpointAssignment, ref contracts.ArtifactRef) (artifacts.ReadResult, error) {
	var empty artifacts.ReadResult
	spec, _, err := s.checkpointStage(ctx, a)
	if err != nil {
		return empty, err
	}
	run, err := s.GetRun(ctx, a.Run)
	if err != nil {
		return empty, err
	}
	h := run.WorkerCheckpoint
	if h == nil || h.Phase != "resume" || h.Holder != a.Stage || !h.Artifact.SameExact(ref) || run.InputActiveUntil == nil || spec.CanAskHuman() {
		return empty, ErrInvalid
	}
	var receiver bool
	if err := s.db.QueryRow(ctx, checkpointReceiverSQL, a.Run, a.Stage).Scan(&receiver); err != nil {
		return empty, err
	}
	if !receiver {
		return empty, ErrInvalid
	}
	d, err := s.decision(ctx, a.Run)
	if err != nil || d.owner != run.OwnerID || d.answered == nil || d.body.Choice == "" {
		return empty, ErrInvalid
	}
	result, e, err := s.openCheckpoint(ctx, a.Run, *h)
	if err != nil {
		return empty, err
	}
	if e.Question != d.body.Form.Question || e.Model != spec.ExecutionConfig.Agents[a.Agent].ModelPolicy.Ref.Digest || e.Template != spec.Agents[a.Agent].Template.Ref.Digest {
		return empty, ErrInvalid
	}
	// Keep the authenticated JSON byte-for-byte, including UTF-8 and HTML.
	// Re-encoding a large number of '<' bytes can exceed the transfer bound.
	suffix, err := json.Marshal(struct {
		Answer    string `json:"answer"`
		RequestID string `json:"requestId"`
	}{d.body.Choice, d.id})
	if err != nil || len(suffix) > 4080 {
		return empty, ErrInvalid
	}
	body := append([]byte(`{"snapshot":`), result.Payload.Data...)
	body = append(body, ',')
	body = append(body, suffix[1:]...)
	if len(body) > MaxCheckpointBytes+4096 {
		return empty, ErrInvalid
	}
	result.Payload.Data = body
	return result, nil
}

// AcceptWorkerPause runs under the finalization transaction's parent claim.
// A completed upload alone cannot open a question.
func (s *PostgresTxStore) AcceptWorkerPause(ctx context.Context, run string, p EnterFinalizingParams) error {
	r, err := s.GetRun(ctx, run)
	if err != nil {
		return err
	}
	h := r.WorkerCheckpoint
	if h == nil || h.Source != p.StageExecutionID || !p.Pause.Valid() || h.Invocation != p.Pause.InvocationID || !h.Artifact.SameExact(p.Pause.Artifact) || p.Candidate.Summary != contracts.PauseSummary || len(p.Candidate.Artifacts) != 0 {
		return ErrInvalid
	}
	if h.Phase == "accepted" {
		return nil
	}
	if h.Phase != "uploaded" || p.ActiveDeadline.IsZero() {
		return ErrInvalid
	}
	if err := s.checkUploadDeadline(ctx, min(p.ActiveDeadline.UnixMicro(), h.DeadlineUS)); err != nil {
		return err
	}
	h.Phase = "accepted"
	h.DeadlineUS = min(p.ActiveDeadline.UnixMicro(), h.DeadlineUS)
	return s.saveCheckpointHold(ctx, run, *h)
}

func (s *PostgresTxStore) checkUploadDeadline(ctx context.Context, deadline int64) error {
	var live bool
	if err := s.tx.QueryRow(ctx, `SELECT clock_timestamp()<$1::timestamptz`, time.UnixMicro(deadline)).Scan(&live); err != nil {
		return err
	}
	if !live {
		return ErrInvalid
	}
	return nil
}

// AdvanceWorkerCheckpoint shares the transaction that creates the selected
// successor. The owning Run's exact pin survives both changes of holder.
func (s *PostgresTxStore) AdvanceWorkerCheckpoint(ctx context.Context, run, from, to string) error {
	r, err := s.GetRun(ctx, run)
	if err != nil {
		return err
	}
	h := r.WorkerCheckpoint
	if h == nil || h.Holder != from || from == to {
		return ErrInvalid
	}
	switch h.Phase {
	case "accepted":
		h.Phase = "waiting"
	case "waiting":
		if r.InputActiveUntil == nil || r.InputAnsweredAt == nil {
			return ErrInvalid
		}
		h.Phase = "resume"
	default:
		return ErrInvalid
	}
	h.Holder = to
	return s.saveCheckpointHold(ctx, run, *h)
}

// ClaimExpiredWorkerUpload locks one unowned expired generation. Its caller
// must end the Run within the same transaction. An empty ID means no work.
func (s *PostgresTxStore) ClaimExpiredWorkerUpload(ctx context.Context, claim string, duration time.Duration, excluded []string) (string, error) {
	if validateOpaque("claimID", claim) != nil || duration.Microseconds() <= 0 {
		return "", ErrInvalid
	}
	var run string
	err := s.tx.QueryRow(ctx, claimExpiredUploadSQL, claim, duration.Microseconds(), excluded).Scan(&run)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	_, err = s.LockClaimedRunState(ctx, run, claim, RunRunning)
	return run, err
}
