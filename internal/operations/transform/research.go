package transform

import (
	"context"
	"errors"
	"slices"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/findingintake"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/operations"
)

// A selector contains no value, confidence, destination channel or arbitrary
// Artifact ref. Only retained descriptors supplied by the owners may be read.
type observationSelection struct {
	Schema     string `json:"schema" strictjson:"required"`
	TreeDigest string `json:"treeDigest" strictjson:"required"`
	Facts      []struct {
		ReceiptID    string `json:"receiptId" strictjson:"required"`
		SourceDigest string `json:"sourceDigest" strictjson:"required"`
	} `json:"facts" strictjson:"required"`
	Audit *auditSelection `json:"audit,omitempty"`
}

type auditSelection struct {
	AuditID     string `json:"auditId" strictjson:"required"`
	ExecutionID string `json:"executionId" strictjson:"required"`
	Evidence    []struct {
		RecordDigest string `json:"recordDigest" strictjson:"required"`
		SourceDigest string `json:"sourceDigest" strictjson:"required"`
	} `json:"evidence" strictjson:"required"`
}

type preparedReadings struct{ facts, evidence [][]byte }

func (m *module) selectedReadings(ctx context.Context, t stageTx, c operations.Call, inputs map[string]artifactops.Input) (preparedReadings, error) {
	if _, err := t.projectInput(ctx, c, "selection"); err != nil {
		if artifacts.IsExactReferenceRejection(err) {
			return preparedReadings{}, invalid()
		}
		return preparedReadings{}, err
	}
	var s observationSelection
	raw := inputs["selection"].Data
	if !utf8.Valid(raw) || strictjson.DecodeNonNull(raw, &s) != nil || s.Schema != "contractor.research.selection.v1" ||
		s.TreeDigest != contentdigest.Bytes(inputs["tree"].Data) || len(s.Facts) > artifactops.MaxTreeQuestions {
		return preparedReadings{}, invalid()
	}
	if a := s.Audit; a != nil {
		if !contracts.ValidResourceID(a.AuditID) || !contracts.ValidResourceID(a.ExecutionID) || len(a.Evidence) == 0 ||
			len(a.Evidence)+len(s.Facts) > artifactops.MaxTreeQuestions {
			return preparedReadings{}, invalid()
		}
		for _, e := range a.Evidence {
			if !contentdigest.Valid(e.RecordDigest) || !contentdigest.Valid(e.SourceDigest) {
				return preparedReadings{}, invalid()
			}
		}
	}
	selected, err := m.loadReadings(ctx, t, s)
	if artifacts.IsExactReferenceRejection(err) || errors.Is(err, findingintake.ErrInvalid) || errors.Is(err, findingintake.ErrNotFound) ||
		errors.Is(err, auditstore.ErrInvalid) || errors.Is(err, auditstore.ErrNotFound) {
		return preparedReadings{}, invalid()
	}
	return selected, err
}

func (m *module) loadReadings(ctx context.Context, t stageTx, s observationSelection) (preparedReadings, error) {
	var out preparedReadings
	repo := m.storage.Repository(t.tx)
	if len(s.Facts) > 0 {
		var ids []string
		for _, f := range s.Facts {
			if !contracts.ValidResourceID(f.ReceiptID) || !contentdigest.Valid(f.SourceDigest) {
				return out, invalid()
			}
			if !slices.Contains(ids, f.ReceiptID) {
				ids = append(ids, f.ReceiptID)
			}
		}
		receipts, err := findingintake.ProjectFactSources(ctx, t.tx, m.storage, t.owner.OwnerID, t.owner.ProjectID, ids)
		if err != nil {
			return out, err
		}
		var sources []contracts.ExactArtifact
		for _, f := range s.Facts {
			exact, err := selectedSource(receipts[f.ReceiptID], f.SourceDigest)
			if err != nil {
				return out, err
			}
			sources = append(sources, exact)
		}
		scope, _ := artifacts.ProjectScope(t.owner.ProjectID)
		out.facts, err = readResearchBatch(ctx, repo, scope, sources)
		if err != nil {
			return out, err
		}
	}
	if s.Audit != nil {
		var err error
		out.evidence, err = m.auditReadings(ctx, t, repo, *s.Audit)
		if err != nil {
			return out, err
		}
	}
	return out, nil
}

func selectedSource(sources []contracts.ExactArtifact, digest string) (contracts.ExactArtifact, error) {
	var selected contracts.ExactArtifact
	for _, s := range sources {
		if s.Digest != digest {
			continue
		}
		if selected.Digest != "" {
			return contracts.ExactArtifact{}, invalid()
		}
		selected = s
	}
	if selected.Digest == "" {
		return selected, invalid()
	}
	return selected, nil
}

func (m *module) auditReadings(ctx context.Context, t stageTx, repo *artifactpostgres.Repository, a auditSelection) ([][]byte, error) {
	q := querystore.New(t.tx, m.storage)
	owner, err := q.Get(ctx, t.owner.OwnerID, a.AuditID)
	if err != nil {
		return nil, err
	}
	if owner.ProjectID != t.owner.ProjectID {
		return nil, invalid()
	}
	links, err := q.ListExecutionEvidence(ctx, a.AuditID, a.ExecutionID)
	if err != nil {
		return nil, err
	}
	// The execution index contains acknowledged annotations only. A similarly
	// shaped upload, a selected-source link or a terminal report cannot match.
	var documents []contracts.ExactArtifact
	for _, link := range links {
		documents = append(documents, link.Artifact)
	}
	var selected []contracts.ExactArtifact
	for _, e := range a.Evidence {
		record, err := selectedSource(documents, e.RecordDigest)
		if err != nil {
			return nil, err
		}
		selected = append(selected, record)
	}
	scope, _ := artifacts.AuditScope(a.AuditID)
	records, err := readResearchBatch(ctx, repo, scope, selected)
	if err != nil {
		return nil, err
	}
	var sources []contracts.ExactArtifact
	for i, raw := range records {
		var record auditcontract.EvidenceRecord
		if strictjson.Decode(raw, &record) != nil || record.Validate() != nil || record.Origin.AuditID != a.AuditID || record.Origin.ExecutionID != a.ExecutionID {
			return nil, invalid()
		}
		var choices []contracts.ExactArtifact
		for _, s := range record.Sources {
			choices = append(choices, s.Exact())
		}
		source, err := selectedSource(choices, a.Evidence[i].SourceDigest)
		if err != nil {
			return nil, err
		}
		sources = append(sources, source)
	}
	return readResearchBatch(ctx, repo, scope, sources)
}

// A bounded batch checks actual metadata before any payload fetch, even if a
// retained descriptor is corrupt. Different receipts can select the same ref.
func readResearchBatch(ctx context.Context, repo *artifactpostgres.Repository, scope artifacts.Scope, pins []contracts.ExactArtifact) ([][]byte, error) {
	refs := make([]contracts.ArtifactRef, len(pins))
	requests := make([]artifactpostgres.ExactReadRequest, len(pins))
	for i, pin := range pins {
		if pin.Validate() != nil || pin.MediaType != "application/json" || pin.SizeBytes > artifactops.MaxResearchBytes {
			return nil, invalid()
		}
		refs[i] = pin.Ref
		requests[i] = artifactpostgres.ExactReadRequest{Scope: scope, Ref: pin.Ref}
	}
	actual, err := repo.DescribeExact(ctx, scope, refs)
	if err != nil {
		return nil, err
	}
	for i, pin := range pins {
		if pin.Verify(actual[i]) != nil {
			return nil, invalid()
		}
	}
	reads, err := repo.ReadExactBatch(ctx, requests)
	if err != nil {
		return nil, err
	}
	out := make([][]byte, len(reads))
	for i, r := range reads {
		if pins[i].Verify(r.Exact()) != nil {
			return nil, invalid()
		}
		out[i] = r.Payload.Data
	}
	return out, nil
}
