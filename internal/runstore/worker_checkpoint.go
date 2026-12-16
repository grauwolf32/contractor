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
	Fork          *resolved.ForkStep      `json:"fork,omitempty"`
	ForkRevisions []string                `json:"forkRevisions,omitempty"`
	HoldUntilUS   int64                   `json:"holdUntilUs,omitempty"`
	Generation    string                  `json:"generation,omitempty"`
	Source        string                  `json:"source"`
	Holder        string                  `json:"holder"`
	Phase         string                  `json:"phase"`
	Allocation    string                  `json:"allocation"`
	Invocation    string                  `json:"invocation"`
	Artifact      contracts.ArtifactRef   `json:"artifact"`
	KeyID         string                  `json:"keyId"`
	Digest        string                  `json:"digest"`
	Parts         []contracts.ArtifactRef `json:"parts,omitempty"`
	DeadlineUS    int64                   `json:"deadlineUs"`
}

// A second question on the same physical Stage uses the first request ID
// for its immutable artifact names. The durable allocation never changes.
func (h WorkerCheckpointHold) GenerationID() string {
	if h.Generation != "" {
		return h.Generation
	}
	return h.Source
}

func (h WorkerCheckpointHold) LocalResume() bool {
	return h.Phase == "resume" && h.Holder == h.Source
}

func (h WorkerCheckpointHold) usesReplyBinding() bool {
	return h.LocalResume() || h.Phase == "uploaded" && h.Generation != ""
}

func (h WorkerCheckpointHold) valid(run string) bool {
	if f := h.Fork; f != nil && (f.Count < 1 || f.Count > resolved.MaxForkBranches || f.Position < 0 || f.Position > f.Count+1 ||
		f.Join() && !f.Resume || f.Capture() != (h.Source == h.Holder) || h.Generation != "" || h.HoldUntilUS != 0 || len(h.Parts) > 0 ||
		h.Phase != "accepted" && (h.Phase != "uploaded" || !f.Capture())) {
		return false
	}
	if h.Fork == nil && h.ForkRevisions != nil || h.Fork != nil && len(h.ForkRevisions) != max(0, h.Fork.Position-1) {
		return false
	}
	for _, rev := range h.ForkRevisions {
		if !contracts.ValidResourceID(rev) {
			return false
		}
	}
	if h.Generation != "" && (len(h.Parts) == 0 || h.Generation == h.Source || !contracts.ValidResourceID(h.Generation)) {
		return false
	}
	switch h.Phase {
	case "holding":
		if h.HoldUntilUS <= 0 || h.Holder != h.Source {
			return false
		}
	case "accepted":
		if h.HoldUntilUS < 0 || h.Fork == nil && h.Holder != h.Source {
			return false
		}
	case "uploaded", "waiting", "resume":
		if h.HoldUntilUS != 0 || h.Phase == "uploaded" && h.Holder != h.Source || h.Phase == "waiting" && h.Holder == h.Source {
			return false
		}
	default:
		return false
	}
	if len(h.Parts) > 2 || h.Parts != nil && len(h.Parts) == 0 {
		return false
	}
	for i, part := range h.Parts {
		if part.ValidateExact() != nil || part.Namespace != h.Artifact.Namespace || !strings.HasPrefix(part.Name, "events-") ||
			i > 0 && part.Name == h.Parts[0].Name ||
			i == len(h.Parts)-1 && part.Name != partBinding(run, h.GenerationID()).Name {
			return false
		}
	}
	ref := contracts.CheckpointBinding(run, h.GenerationID())
	return h.Artifact.ValidateExact() == nil && h.Artifact.Namespace == ref.Namespace && h.Artifact.Name == ref.Name &&
		contracts.ValidResourceID(h.Source) && contracts.ValidResourceID(h.Holder) && contracts.ValidResourceID(h.Allocation) && contracts.ValidBoundedOpaqueWorkerID(h.Invocation) &&
		len(h.KeyID) == 71 && len(h.Digest) == 71 && h.DeadlineUS > 0
}

func (h WorkerCheckpointHold) aad(run string) []byte {
	data, _ := json.Marshal([]string{"worker-checkpoint-v1", run, h.Source, h.GenerationID(), h.Allocation, h.Invocation, h.KeyID, h.Digest})
	return data
}

// CheckpointAssignment is built from the current allocation grant by the RPC
// owner. Every database effect independently checks durable allocation identity.
type CheckpointAssignment struct {
	Run, Stage, Allocation, Agent, Namespace string
	PlannerTimeout                           time.Duration
	BindingName                              string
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
	Fork         bool              `json:"fork,omitempty"`
	Version      int               `json:"version"`
	Run          string            `json:"runId"`
	Source       string            `json:"source"`
	Template     string            `json:"templateDigest"`
	Model        string            `json:"modelDigest"`
	Invocation   string            `json:"invocationId"`
	SDK          string            `json:"sdkInvocationId"`
	Session      string            `json:"sessionId"`
	Question     string            `json:"question"`
	Operation    int               `json:"operationId"`
	ModelCalls   int               `json:"modelCalls"`
	ToolCalls    int               `json:"toolCalls"`
	TotalTokens  int               `json:"totalTokens"`
	Events       []json.RawMessage `json:"events,omitempty"`
	Prefix       *checkpointPart   `json:"prefix,omitempty"`
	CoveredReply string            `json:"coveredReply,omitempty"`
	parts        []checkpointPart
	Compact      *compactResume `json:"compact,omitempty"`
}

type checkpointEvent struct {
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

var checkpointSessionID = regexp.MustCompile("^adk-session-[0-9a-f]{32}$")

func decodeCheckpoint(data []byte, run, source string) (checkpointEnvelope, error) {
	var envelope checkpointEnvelope
	if len(data) > MaxCheckpointBytes || strictjson.DecodeNonNull(data, &envelope) != nil ||
		envelope.Version != 1 || envelope.Run != run || (source != "" && envelope.Source != source) || !contracts.ValidResourceID(envelope.Source) || !contracts.ValidBoundedOpaqueWorkerID(envelope.Invocation) ||
		!checkpointSessionID.MatchString(envelope.Session) ||
		len(envelope.Events) < 2 || len(envelope.Events) > 512 || envelope.ToolCalls < 1 || envelope.ToolCalls > 512 ||
		!envelope.Fork && (envelope.Operation < 1 || envelope.Operation > envelope.ToolCalls || envelope.Question == "") ||
		envelope.Fork && (envelope.Operation != 0 || envelope.Question != "" || envelope.ModelCalls != 1 || envelope.Compact != nil || envelope.Prefix != nil || envelope.CoveredReply != "") ||
		envelope.ModelCalls < 1 || envelope.TotalTokens < 0 || len(envelope.Question) > 2048 {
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
		var event checkpointEvent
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
	if !spec.CanCheckpoint() {
		return ErrInvalid
	}
	r, err := s.GetRun(ctx, a.Run)
	if err != nil {
		return err
	}
	source := a.Stage
	if h := r.WorkerCheckpoint; h != nil && h.usesReplyBinding() && r.InputStageID != nil {
		source = *r.InputStageID
	}
	if !validUploadSource(r, a, source) {
		return ErrInvalid
	}
	return nil
}

func validUploadSource(run WorkflowRun, a CheckpointAssignment, source string) bool {
	if a.BindingName != contracts.CheckpointBinding(a.Run, source).Name {
		return false
	}
	h := run.WorkerCheckpoint
	if h != nil && h.usesReplyBinding() {
		return h.Allocation == a.Allocation && h.Source == a.Stage && run.InputStageID != nil && source == *run.InputStageID
	}
	return source == a.Stage
}

func (s *PostgresStore) WriteWorkerCheckpoint(ctx context.Context, a CheckpointAssignment, data []byte) (artifacts.WriteResult, error) {
	var result artifacts.WriteResult
	envelope, err := decodeCheckpoint(data, a.Run, "")
	if err != nil {
		return result, err
	}
	cipher := s.inputCipher
	if cipher == nil || cipher.KeyID() == "" {
		return result, ErrInputUnavailable
	}
	err = pg.Within(ctx, s.db, pgx.TxOptions{}, func(tx pgx.Tx) error {
		store := NewPostgresTxStore(tx, s.storage)
		if _, err := store.LockRunState(ctx, a.Run, RunRunning, RunWaiting); err != nil {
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
		if !spec.CanCheckpoint() || spec.Fork.Capture() != envelope.Fork || agent.Namespace != a.Namespace || envelope.Model != model.Ref.Digest || envelope.Template != agent.Template.Ref.Digest ||
			!envelope.validWindows(model, contracts.EffectiveContextManagement(agent.ContextManagement, agent.Template)) {
			return ErrInvalid
		}
		run, err := store.GetRun(ctx, a.Run)
		if err != nil {
			return err
		}
		if !validUploadSource(run, a, envelope.Source) {
			return ErrInvalid
		}
		workflow, err := resolved.DecodeResolvedWorkflowSnapshot(run.WorkflowSnapshot)
		if err != nil {
			return ErrInvalid
		}
		deadline := admitted.Add(spec.StageTimeoutSeconds.Duration(a.PlannerTimeout))
		if envelope.Fork {
			if !workflow.Stages[workflow.EntryStage].Fork.Capture() || run.StartedAt == nil {
				return ErrInvalid
			}
			deadline = run.StartedAt.Add(spec.StageTimeoutSeconds.Duration(0))
			stage, err := store.GetStageExecution(ctx, a.Stage)
			if err != nil {
				return err
			}
			if stage.StageName != workflow.EntryStage {
				return ErrInvalid
			}
			if _, err = forkExcerpts(envelope, stage.StageContext); err != nil {
				return err
			}
			result, err = store.commitUpload(ctx, run, envelope, a.Allocation, deadline, data, false, cipher)
			return err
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
		result, err = store.commitUpload(ctx, run, envelope, a.Allocation, deadline, data, workflow.Stages[wait.On.Succeeded.NextStage].CanAskHuman(), cipher)
		return err
	})
	if err != nil {
		return artifacts.WriteResult{}, err
	}
	result.MediaType = CheckpointMediaType
	result.Size = int64(len(data))
	return result, nil
}

// The caller holds the active Run and admitted source stage locks.
// Any error rolls back both the new bindings and the previous holder set.
func (s *PostgresTxStore) commitUpload(ctx context.Context, run WorkflowRun, envelope checkpointEnvelope, allocation string, deadline time.Time, data []byte, allowFollowUp bool, cipher InputCipher) (artifacts.WriteResult, error) {
	var result artifacts.WriteResult
	h := WorkerCheckpointHold{Phase: "uploaded", Source: envelope.Source, Holder: envelope.Source, Allocation: allocation, Invocation: envelope.Invocation, KeyID: cipher.KeyID(), Digest: cipher.InputDigest(data)}
	scope, err := artifacts.RunScope(run.RunID)
	if err != nil {
		return result, err
	}
	tx := s.tx
	repo := s.storage.Repository(tx)
	old := run.WorkerCheckpoint
	if envelope.Fork {
		w, err := resolved.DecodeResolvedWorkflowSnapshot(run.WorkflowSnapshot)
		if err != nil || !w.Stages[w.EntryStage].Fork.Capture() {
			return result, ErrInvalid
		}
		h.Fork = w.Stages[w.EntryStage].Fork
	}
	if old != nil && old.usesReplyBinding() {
		h.Source, h.Holder, h.Generation = old.Source, old.Source, envelope.Source
	}
	if old != nil && old.Phase != "resume" {
		if err := s.checkUploadDeadline(ctx, old.DeadlineUS); err != nil {
			return artifacts.WriteResult{}, err
		}
		if old.Phase != "uploaded" || string(old.aad(run.RunID)) != string(h.aad(run.RunID)) {
			return artifacts.WriteResult{}, ErrConflict
		}
		if len(old.Parts) > 0 {
			if _, _, err := s.WithInputCipher(cipher).openCheckpoint(ctx, run.RunID, *old); err != nil {
				return artifacts.WriteResult{}, err
			}
		}
		existing, err := repo.Metadata(ctx, scope, old.Artifact)
		if err != nil {
			return artifacts.WriteResult{}, err
		}
		if !existing.Current || !existing.Frozen || !existing.Ref.SameExact(old.Artifact) {
			return artifacts.WriteResult{}, ErrInvalid
		}
		result = artifacts.WriteResult{Ref: old.Artifact, BindingCreatedAt: existing.BindingCreatedAt, RevisionCreatedAt: existing.CreatedAt}
		return result, nil
	}
	// An existing consumer keeps its reserved place while replacing
	// its manifest. ArtifactStore charges both new revisions before
	// the transaction can close any previous reference.
	if old == nil {
		if err := pg.LockAdvisory(ctx, tx, pg.NewAdvisoryKey("run-input-capacity")); err != nil {
			return artifacts.WriteResult{}, err
		}
		var available bool
		if err := tx.QueryRow(ctx, checkpointCapacitySQL, run.OwnerID).Scan(&available); err != nil {
			return artifacts.WriteResult{}, err
		}
		if !available {
			return artifacts.WriteResult{}, ErrInputCapacity
		}
	}
	h.DeadlineUS = deadline.UnixMicro()
	if old != nil {
		if run.InputActiveUntil == nil || old.Holder != h.Source || len(old.Parts) != 1 || old.Generation != "" {
			return artifacts.WriteResult{}, ErrInvalid
		}
		if old.LocalResume() {
			h.DeadlineUS = run.InputActiveUntil.UnixMicro()
		} else {
			h.DeadlineUS = min(h.DeadlineUS, run.InputActiveUntil.UnixMicro())
		}
	}
	if err := s.checkUploadDeadline(ctx, h.DeadlineUS); err != nil {
		return artifacts.WriteResult{}, err
	}
	var sealed []byte
	if allowFollowUp || old != nil {
		sealed, err = s.sealParts(ctx, scope, run, envelope, &h, cipher)
		if err != nil {
			return artifacts.WriteResult{}, err
		}
	} else {
		if envelope.Prefix != nil || envelope.CoveredReply != "" {
			return artifacts.WriteResult{}, ErrInvalid
		}
		sealed, err = cipher.SealCheckpoint(data, h.aad(run.RunID))
		if err != nil {
			return artifacts.WriteResult{}, ErrInputUnavailable
		}
	}
	ref := contracts.CheckpointBinding(run.RunID, envelope.Source)
	result, err = s.storage.TxRepository(tx).CreateTemporary(ctx, scope, ref, artifacts.Payload{MediaType: "application/octet-stream", Data: sealed})
	if err != nil {
		return artifacts.WriteResult{}, err
	}
	if err := s.checkUploadDeadline(ctx, h.DeadlineUS); err != nil {
		return artifacts.WriteResult{}, err
	}
	h.Artifact = result.Ref.Clone()
	return result, s.saveCheckpointHold(ctx, run.RunID, h)
}

func (s *PostgresTxStore) saveCheckpointHold(ctx context.Context, run string, h WorkerCheckpointHold) error {
	if !h.valid(run) {
		return ErrInvalid
	}
	data, err := json.Marshal(h)
	if err != nil {
		return err
	}
	tag, err := s.tx.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=$2 WHERE run_id=$1 AND state IN ('running','waiting') AND scheduler_claim_id IS NOT NULL`, run, data)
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
	if err != nil || len(h.Parts) == 0 && s.inputCipher.InputDigest(data) != h.Digest {
		return empty, absent, ErrInputUnavailable
	}
	var parts []checkpointPart
	if len(h.Parts) != 0 {
		data, parts, err = s.openParts(ctx, run, h, data)
		if err != nil {
			return empty, absent, err
		}
	}
	envelope, err := decodeCheckpoint(data, run, h.GenerationID())
	envelope.parts = parts
	if err != nil || h.Invocation != envelope.Invocation || (h.Fork != nil) != envelope.Fork {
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
	if h != nil && h.Fork != nil {
		return s.readFork(ctx, run, spec, a, ref)
	}
	if h == nil || h.Phase != "resume" || h.Holder != a.Stage || !h.Artifact.SameExact(ref) || run.InputActiveUntil == nil {
		return empty, ErrInvalid
	}
	if h.LocalResume() {
		if !spec.CanAskHuman() || h.Allocation != a.Allocation {
			return empty, ErrInvalid
		}
	} else if spec.CanAskHuman() && h.Generation == "" && len(h.Parts) != 1 {
		return empty, ErrInvalid
	}
	var receiver bool
	if err := s.db.QueryRow(ctx, checkpointReceiverSQL, a.Run, a.Stage, h.LocalResume(), a.Allocation, h.Artifact.Revision).Scan(&receiver); err != nil {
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
		Answer    string           `json:"answer"`
		RequestID string           `json:"requestId"`
		Parts     []checkpointPart `json:"parts,omitempty"`
	}{d.body.Choice, d.id, e.parts})
	if err != nil || len(suffix) > 4080 {
		return empty, ErrInvalid
	}
	if h.LocalResume() {
		result.Payload.Data = suffix
		return result, nil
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
	if h == nil || h.Source != p.StageExecutionID || !p.Pause.Valid() || h.Invocation != p.Pause.InvocationID || !h.Artifact.SameExact(p.Pause.Artifact) || (h.Fork == nil && p.Candidate.Summary != contracts.PauseSummary || h.Fork != nil && p.Candidate.Summary != contracts.ForkSummary) || len(p.Candidate.Artifacts) != 0 {
		return ErrInvalid
	}
	if h.Phase == "accepted" {
		return nil
	}
	if h.Phase == "holding" {
		h.Phase = "accepted"
		return s.saveCheckpointHold(ctx, run, *h)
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
	if h.Fork != nil {
		return s.advanceFork(ctx, r, *h, to)
	}
	switch h.Phase {
	case "accepted":
		h.Phase = "waiting"
		h.HoldUntilUS = 0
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
func (s *PostgresTxStore) ClaimExpiredWorkerUpload(ctx context.Context, claim string, duration time.Duration, excluded []string) (string, WorkflowRunState, error) {
	if validateOpaque("claimID", claim) != nil || duration.Microseconds() <= 0 {
		return "", "", ErrInvalid
	}
	var run string
	err := s.tx.QueryRow(ctx, claimExpiredUploadSQL, claim, duration.Microseconds(), excluded).Scan(&run)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", "", nil
	}
	if err != nil {
		return "", "", err
	}
	state, err := s.LockClaimedRunState(ctx, run, claim, RunRunning, RunWaiting)
	return run, state, err
}
