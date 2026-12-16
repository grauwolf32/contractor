package runstore

import (
	"context"
	"encoding/json"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// A fork shares only text excerpts of declared, exact source inputs. Project
// before delivery, so no Session, tool IDs or parent instructions leave the
// Server for a branch. One closed read batch is the only supported boundary.
func forkExcerpts(e checkpointEnvelope, pins StageContextSnapshot) ([]string, error) {
	if !e.Fork || len(e.Events) != 3 || e.ToolCalls < 1 || e.ToolCalls > 512 {
		return nil, ErrInvalid
	}
	calls := map[string]string{}
	var texts []string
	for i, raw := range e.Events {
		var event checkpointEvent
		if strictjson.DecodeNonNull(raw, &event) != nil || len(event.LongRunning) != 0 {
			return nil, ErrInvalid
		}
		if i == 0 {
			if event.Author != "user" || len(event.Content.Parts) != 1 {
				return nil, ErrInvalid
			}
			continue
		}
		if event.Author != "contractor_worker" || len(event.Content.Parts) != e.ToolCalls {
			return nil, ErrInvalid
		}
		for _, part := range event.Content.Parts {
			if i == 1 {
				var p struct {
					Call struct {
						ID   string          `json:"id"`
						Name string          `json:"name"`
						Args json.RawMessage `json:"args"`
					} `json:"function_call"`
				}
				if strictjson.DecodeNonNull(part, &p) != nil || p.Call.ID == "" || calls[p.Call.ID] != "" || p.Call.Name != "read_input" && p.Call.Name != "read_artifact" {
					return nil, ErrInvalid
				}
				calls[p.Call.ID] = p.Call.Name
				continue
			}
			var p struct {
				Result struct {
					ID       string          `json:"id"`
					Name     string          `json:"name"`
					Response json.RawMessage `json:"response"`
				} `json:"function_response"`
			}
			if strictjson.DecodeNonNull(part, &p) != nil || p.Result.Name == "" || calls[p.Result.ID] != p.Result.Name {
				return nil, ErrInvalid
			}
			delete(calls, p.Result.ID)
			var read struct {
				Artifact contracts.ArtifactRef `json:"artifact"`
				Text     *string               `json:"text"`
			}
			if json.Unmarshal(p.Result.Response, &read) != nil || read.Text == nil || read.Artifact.ValidateExact() != nil {
				return nil, ErrInvalid
			}
			match := false
			for _, pin := range pins.Artifacts {
				if pin.Required && pin.Artifact != nil && pin.Artifact.SameExact(read.Artifact) {
					match = true
					break
				}
			}
			if !match {
				return nil, ErrInvalid
			}
			texts = append(texts, *read.Text)
		}
	}
	if len(calls) != 0 || len(texts) != e.ToolCalls {
		return nil, ErrInvalid
	}
	return texts, nil
}

func (s *PostgresStore) readFork(ctx context.Context, r WorkflowRun, spec resolved.ResolvedStage, a CheckpointAssignment, ref contracts.ArtifactRef) (artifacts.ReadResult, error) {
	h := r.WorkerCheckpoint
	var empty artifacts.ReadResult
	if h.Phase != "accepted" || h.Holder != a.Stage || !h.Artifact.SameExact(ref) || spec.Fork == nil || *spec.Fork != *h.Fork || spec.Fork.Capture() {
		return empty, ErrInvalid
	}
	var live bool
	if err := s.db.QueryRow(ctx, `SELECT EXISTS (SELECT FROM stage_executions WHERE run_id=$1 AND transition_action='next' AND transition_target_execution_id=$2 AND $3::bigint>extract(epoch from clock_timestamp())*1000000)`, a.Run, a.Stage, h.DeadlineUS).Scan(&live); err != nil {
		return empty, err
	}
	if !live {
		return empty, ErrInvalid
	}
	source, err := s.GetStageExecution(ctx, h.Source)
	if err != nil {
		return empty, err
	}
	w, err := resolved.DecodeResolvedWorkflowSnapshot(r.WorkflowSnapshot)
	if err != nil || source.RunID != a.Run || source.StageName != w.EntryStage || source.State != StageSucceeded {
		return empty, ErrInvalid
	}
	name := w.EntryStage
	for i := 0; i < spec.Fork.Position; i++ {
		name = w.Stages[name].On.Succeeded.NextStage
	}
	expected := w.Stages[name]
	if expected.Fork == nil || *expected.Fork != *spec.Fork || expected.Agents[a.Agent].Template.Ref != spec.Agents[a.Agent].Template.Ref ||
		expected.Agents[a.Agent].Namespace != a.Namespace || expected.ExecutionConfig.Agents[a.Agent].ModelPolicy.Ref != spec.ExecutionConfig.Agents[a.Agent].ModelPolicy.Ref {
		return empty, ErrInvalid
	}
	result, e, err := s.openCheckpoint(ctx, r.RunID, *h)
	if err != nil {
		return empty, err
	}
	if e.Model != spec.ExecutionConfig.Agents[a.Agent].ModelPolicy.Ref.Digest {
		return empty, ErrInvalid
	}
	if spec.Fork.Join() {
		if !spec.Fork.Resume || e.Template != spec.Agents[a.Agent].Template.Ref.Digest {
			return empty, ErrInvalid
		}
		return result, nil
	}
	texts, err := forkExcerpts(e, source.StageContext)
	if err != nil {
		return empty, err
	}
	data, err := json.Marshal(struct {
		Position int      `json:"position"`
		Count    int      `json:"count"`
		Excerpts []string `json:"excerpts"`
	}{spec.Fork.Position, spec.Fork.Count, texts})
	if err != nil || len(data) > MaxCheckpointBytes {
		return empty, ErrInvalid
	}
	result.Payload.Data = data
	return result, nil
}

// Advance only with the ordinary completion + successor transaction. Positions
// are consumed once. The result owner retains the exact accepted revision.
func (s *PostgresTxStore) advanceFork(ctx context.Context, r WorkflowRun, h WorkerCheckpointHold, to string) error {
	if h.Phase != "accepted" || h.Fork.Join() {
		return ErrInvalid
	}
	prior, err := s.GetStageExecution(ctx, h.Holder)
	if err != nil {
		return err
	}
	next, err := s.GetStageExecution(ctx, to)
	if err != nil {
		return err
	}
	if prior.RunID != r.RunID || next.RunID != r.RunID || prior.State != StageSucceeded || prior.AcceptedResult == nil ||
		next.State != StagePreparing || next.PreviousExecutionID != nil || next.Attempt != 1 {
		return ErrInvalid
	}
	spec, err := resolved.DecodeResolvedStageSnapshot(prior.StageSpecSnapshot)
	if err != nil || spec.Fork == nil || *spec.Fork != *h.Fork || spec.On.Succeeded.NextStage != next.StageName {
		return ErrInvalid
	}
	if !h.Fork.Capture() {
		if len(prior.AcceptedResult.Artifacts) != 1 {
			return ErrInvalid
		}
		for key, ref := range prior.AcceptedResult.Artifacts {
			from := spec.Result.Artifacts[key].From
			if ref.ValidateExact() != nil || from == nil || ref.Namespace != from.Namespace || ref.Name != from.Name {
				return ErrInvalid
			}
			h.ForkRevisions = append(h.ForkRevisions, *ref.Revision)
		}
	}
	h.Fork.Position++
	h.Holder = to
	target, err := resolved.DecodeResolvedStageSnapshot(next.StageSpecSnapshot)
	if err != nil || target.Fork == nil || *target.Fork != *h.Fork {
		return ErrInvalid
	}
	if h.Fork.Join() {
		if len(next.StageContext.Artifacts) != h.Fork.Count {
			return ErrInvalid
		}
		for i, rev := range h.ForkRevisions {
			key := resolved.ForkInput(i + 1)
			pin := next.StageContext.Artifacts[key]
			src := target.Context.Artifacts[key]
			if !pin.Required || pin.Artifact == nil || !pin.Artifact.SameExact(contracts.ArtifactRef{Namespace: src.Namespace, Name: src.Name, Revision: &rev}) {
				return ErrInvalid
			}
		}
		if !h.Fork.Resume {
			_, err = s.tx.Exec(ctx, `UPDATE workflow_runs SET worker_checkpoint=NULL WHERE run_id=$1`, r.RunID)
			return err
		}
	}
	return s.saveCheckpointHold(ctx, r.RunID, h)
}
