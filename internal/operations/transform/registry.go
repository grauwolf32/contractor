package transform

import (
	"context"
	"errors"
	"fmt"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/operations"
)

// A Project owner selects one exact Audit version. Never follow a parent
// outside the returned page or silently bind it to a newer revision.
func (m *module) registryView(ctx context.Context, t stageTx, c operations.Call, raw []byte) (artifactops.ResearchRegistry, error) {
	var view artifactops.ResearchRegistry
	if _, err := t.projectInput(ctx, c, "selection"); err != nil {
		if artifacts.IsExactReferenceRejection(err) {
			return view, invalid()
		}
		return view, err
	}
	var s struct {
		Schema        string            `json:"schema" strictjson:"required"`
		AuditID       string            `json:"auditId" strictjson:"required"`
		AuditRevision uint64            `json:"auditRevision" strictjson:"required"`
		Fields        map[string]string `json:"fields" strictjson:"required"`
	}
	if !utf8.Valid(raw) || strictjson.DecodeNonNull(raw, &s) != nil || s.Schema != "contractor.research.registry-selection.v1" || !contracts.ValidResourceID(s.AuditID) || s.AuditRevision == 0 || s.AuditRevision > contracts.MaxExactInteger {
		return view, invalid()
	}
	q := querystore.New(t.tx, m.storage)
	check := func() error {
		a, err := q.Get(ctx, t.owner.OwnerID, s.AuditID)
		if errors.Is(err, auditstore.ErrNotFound) || errors.Is(err, auditstore.ErrInvalid) {
			return invalid()
		}
		if err != nil {
			return err
		}
		if a.ProjectID != t.owner.ProjectID || a.Revision != s.AuditRevision || a.DeletionRequestedAt != nil {
			return invalid()
		}
		return nil
	}
	if err := check(); err != nil {
		return view, err
	}
	page, err := q.ListHypotheses(ctx, auditstore.ListHypothesesParams{OwnerID: t.owner.OwnerID, AuditID: s.AuditID, Limit: artifactops.MaxRegistryVersions})
	if errors.Is(err, auditstore.ErrNotFound) || errors.Is(err, auditstore.ErrInvalid) {
		return view, invalid()
	}
	if err != nil {
		return view, err
	}
	if page.NextOrdinal != nil || page.PendingFixedCount != 0 || len(page.Items) == 0 {
		return view, invalid()
	}
	if err := check(); err != nil {
		return view, err
	}
	view = artifactops.ResearchRegistry{Schema: "contractor.research.registry.v1", AuditID: s.AuditID, AuditRevision: s.AuditRevision, Fields: s.Fields}
	return projectRegistry(view, page.Items)
}

// Project a complete authorized page. Parent references must resolve by
// both identity and revision. Encode owns validation of the resulting graph.
func projectRegistry(view artifactops.ResearchRegistry, rows []auditstore.Hypothesis) (artifactops.ResearchRegistry, error) {
	keys := map[auditcontract.HypothesisRef]string{}
	for _, row := range rows {
		h := row.Document
		key := fmt.Sprintf("H%d", row.Ordinal)
		keys[auditcontract.HypothesisRef{ID: h.ID, Revision: h.Revision}] = key
		view.Hypotheses = append(view.Hypotheses, artifactops.RegistryVersion{Key: key, ID: h.ID, Revision: h.Revision, Statement: h.Statement, Scope: h.Scope})
	}
	for i, row := range rows {
		if parent := row.Document.Parent; parent != nil {
			key, ok := keys[*parent]
			if !ok {
				return artifactops.ResearchRegistry{}, invalid()
			}
			view.Hypotheses[i].Parent = &key
		}
	}
	return view, nil
}
