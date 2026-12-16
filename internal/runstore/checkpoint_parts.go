package runstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// A manifest is a flat, encrypted index. Only the Server may resolve parts.
// An allocation can read just its root through the ordinary private stream.
type checkpointPart struct {
	Artifact contracts.ArtifactRef `json:"artifact" strictjson:"required"`
	Source   string                `json:"source" strictjson:"required"`
	Count    int                   `json:"count" strictjson:"required"`
	Size     int                   `json:"size" strictjson:"required"`
	Digest   string                `json:"digest" strictjson:"required"`
}
type checkpointManifest struct {
	Header checkpointEnvelope `json:"header" strictjson:"required"`
	Parts  []checkpointPart   `json:"parts" strictjson:"required"`
}

func partBinding(run, source string) contracts.ArtifactRef {
	ref := contracts.CheckpointBinding(run, source)
	ref.Name = "events-" + strings.TrimPrefix(ref.Name, "conversation-")
	return ref
}

func (p checkpointPart) matches(other checkpointPart) bool {
	return p.Artifact.SameExact(other.Artifact) && p.Source == other.Source && p.Count == other.Count && p.Size == other.Size && p.Digest == other.Digest
}

func (p checkpointPart) aad(run string) []byte {
	data, _ := json.Marshal([]string{"worker-events-v1", run, p.Source, p.Digest})
	return data
}

func partDigest(body []byte) string {
	h := sha256.Sum256(body)
	return hex.EncodeToString(h[:])
}

// Preserve raw event encodings, including numbers, UTF-8 and '<' bytes.
func eventBytes(events []json.RawMessage) []byte {
	var b bytes.Buffer
	b.WriteByte('[')
	for i, event := range events {
		if i > 0 {
			b.WriteByte(',')
		}
		b.Write(event)
	}
	b.WriteByte(']')
	return b.Bytes()
}

func snapshotBytes(e checkpointEnvelope, events []json.RawMessage) ([]byte, error) {
	e.Events = nil
	e.Prefix = nil
	data, err := json.Marshal(e)
	if err != nil {
		return nil, ErrInvalid
	}
	data = append(data[:len(data)-1], `,"events":`...)
	data = append(data, eventBytes(events)...)
	data = append(data, '}')
	if len(data) > MaxCheckpointBytes {
		return nil, ErrInvalid
	}
	return data, nil
}

// Verify an earlier reply against the protected owner decision before
// replacing it. The request ID cannot be chosen by the author.
func checkCoveredReply(e, old checkpointEnvelope, d decision) error {
	if d.answered == nil || d.id != e.CoveredReply || d.body.Choice == "" || len(old.Events) < 2 ||
		old.CoveredReply != "" || e.Session != old.Session || e.Invocation != old.Invocation || e.Model != old.Model ||
		e.Template != old.Template || e.TotalTokens < old.TotalTokens || e.ToolCalls <= old.ToolCalls || e.ModelCalls <= old.ModelCalls ||
		len(e.Events) <= len(old.Events) || e.Operation <= old.ToolCalls {
		return ErrInvalid
	}
	var event checkpointEvent
	if strictjson.DecodeNonNull(e.Events[len(old.Events)], &event) != nil || event.ID != "answer-"+d.id || event.Author != "user" || event.Content.Role != "user" || len(event.Content.Parts) != 1 {
		return ErrInvalid
	}
	var reply struct {
		Result struct {
			Name     string `json:"name"`
			ID       string `json:"id"`
			Response struct {
				Choice    string `json:"choice"`
				Operation int    `json:"operationId"`
			} `json:"response"`
		} `json:"function_response"`
	}
	if strictjson.DecodeNonNull(event.Content.Parts[0], &reply) != nil {
		return ErrInvalid
	}
	result := reply.Result
	if result.Name != "ask_human" || result.ID == "" || result.Response.Choice != d.body.Choice || result.Response.Operation != old.Operation {
		return ErrInvalid
	}
	found := false
	for _, raw := range old.Events {
		var prior checkpointEvent
		if strictjson.DecodeNonNull(raw, &prior) != nil {
			return ErrInvalid
		}
		if len(prior.LongRunning) == 1 && prior.LongRunning[0] == result.ID {
			found = true
		}
	}
	if !found {
		return ErrInvalid
	}
	return nil
}

// Store the suffix and the replacement header together. No temporary
// artifact becomes visible between reserving capacity and swapping holds.
func (s *PostgresTxStore) sealParts(ctx context.Context, scope artifacts.Scope, run WorkflowRun, e checkpointEnvelope, h *WorkerCheckpointHold, cipher InputCipher) ([]byte, error) {
	m := checkpointManifest{Header: e}
	m.Header.Prefix = nil
	m.Header.Events = nil
	combined := e.Events
	if old := run.WorkerCheckpoint; old != nil {
		if old.Phase != "resume" || old.Holder != h.Source || len(old.Parts) != 1 || run.InputActiveUntil == nil || run.InputStageID == nil || e.CoveredReply != *run.InputStageID {
			return nil, ErrInvalid
		}
		current := s.WithInputCipher(cipher)
		_, prior, err := current.openCheckpoint(ctx, e.Run, *old)
		if err != nil {
			return nil, err
		}
		if len(prior.parts) != 1 {
			return nil, ErrInvalid
		}
		if e.Prefix != nil {
			if !e.Prefix.matches(prior.parts[0]) || len(prior.Events)+len(e.Events) > 512 {
				return nil, ErrInvalid
			}
			m.Parts = append(m.Parts, *e.Prefix)
			combined = append(prior.Events[:len(prior.Events):len(prior.Events)], e.Events...)
		}
		d, err := current.decision(ctx, e.Run)
		if err != nil {
			return nil, err
		}
		full := e
		full.Events = combined
		if err := checkCoveredReply(full, prior, d); err != nil {
			return nil, err
		}
	} else if e.CoveredReply != "" || e.Prefix != nil {
		return nil, ErrInvalid
	}
	fullData, err := snapshotBytes(e, combined)
	if err != nil {
		return nil, err
	}
	if _, err := decodeCheckpoint(fullData, e.Run, e.Source); err != nil {
		return nil, err
	}
	body := eventBytes(e.Events)
	part := checkpointPart{Source: e.Source, Count: len(e.Events), Size: len(body), Digest: partDigest(body)}
	sealed, err := cipher.SealCheckpoint(body, part.aad(e.Run))
	if err != nil {
		return nil, ErrInputUnavailable
	}
	result, err := s.storage.TxRepository(s.tx).CreateTemporary(ctx, scope, partBinding(e.Run, e.Source), artifacts.Payload{MediaType: "application/octet-stream", Data: sealed})
	if err != nil {
		return nil, err
	}
	part.Artifact = result.Ref.Clone()
	m.Parts = append(m.Parts, part)
	data, err := json.Marshal(m)
	if err != nil {
		return nil, ErrInvalid
	}
	size := len(data)
	for _, p := range m.Parts {
		size += p.Size
		h.Parts = append(h.Parts, p.Artifact.Clone())
	}
	if size > MaxCheckpointBytes {
		return nil, ErrInvalid
	}
	return cipher.SealCheckpoint(data, h.aad(e.Run))
}

func (s *PostgresStore) openParts(ctx context.Context, run string, h WorkerCheckpointHold, raw []byte) ([]byte, []checkpointPart, error) {
	var m checkpointManifest
	if strictjson.DecodeNonNull(raw, &m) != nil || m.Header.Source != h.GenerationID() || m.Header.Run != run || m.Header.Prefix != nil || m.Header.Events != nil ||
		len(m.Parts) != len(h.Parts) || len(m.Parts) < 1 || len(m.Parts) > 2 || m.Parts[len(m.Parts)-1].Source != h.GenerationID() ||
		len(m.Parts) == 2 && m.Header.CoveredReply == "" {
		return nil, nil, ErrInvalid
	}
	scope, err := artifacts.RunScope(run)
	if err != nil {
		return nil, nil, err
	}
	var events []json.RawMessage
	size := len(raw)
	for i, p := range m.Parts {
		ref := partBinding(run, p.Source)
		if !p.Artifact.SameExact(h.Parts[i]) || !contracts.ValidResourceID(p.Source) || p.Artifact.Namespace != ref.Namespace || p.Artifact.Name != ref.Name ||
			p.Count < 1 || p.Count > 512-len(events) || p.Size < 2 || p.Size > MaxCheckpointBytes-size || !archiveDigest.MatchString(p.Digest) {
			return nil, nil, ErrInvalid
		}
		size += p.Size
		value, err := s.storage.Repository(s.db).Read(ctx, scope, p.Artifact)
		if err != nil {
			return nil, nil, err
		}
		if !value.Ref.SameExact(p.Artifact) || value.Payload.MediaType != "application/octet-stream" {
			return nil, nil, ErrInvalid
		}
		data, err := s.inputCipher.OpenCheckpoint(value.Payload.Data, p.aad(run))
		if err != nil || len(data) != p.Size || partDigest(data) != p.Digest {
			return nil, nil, ErrInputUnavailable
		}
		var segment []json.RawMessage
		if strictjson.DecodeNonNull(data, &segment) != nil || len(segment) != p.Count {
			return nil, nil, ErrInvalid
		}
		events = append(events, segment...)
	}
	result, err := snapshotBytes(m.Header, events)
	return result, m.Parts, err
}
