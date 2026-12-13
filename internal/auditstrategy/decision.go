// Package auditstrategy decides which already eligible observations fit one
// continuation. It has no access to the Audit store or to Workflow execution.
package auditstrategy

import (
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/contracts"
)

type Request struct {
	SchemaVersion int      `json:"schemaVersion" strictjson:"required"`
	PolicyID      string   `json:"policyID" strictjson:"required"`
	PolicyVersion int      `json:"policyVersion" strictjson:"required"`
	Parameters    struct{} `json:"parameters" strictjson:"required"`
	Snapshot      Snapshot `json:"snapshot" strictjson:"required"`
}

// Exactly one of Gate and Select must be present. Each call is self-contained.
type Snapshot struct {
	Gate   *Header    `json:"gate,omitempty"`
	Select *Selection `json:"select,omitempty"`
}

type Header struct {
	HasNew         bool `json:"hasNew" strictjson:"required"`
	RemainingTasks int  `json:"remainingTasks" strictjson:"required"`
	RemainingRuns  int  `json:"remainingRuns" strictjson:"required"`
}

type Selection struct {
	Header       Header        `json:"header" strictjson:"required"`
	WantsResults bool          `json:"wantsResults" strictjson:"required"`
	New          []Observation `json:"new" strictjson:"required"`
	Previous     []Observation `json:"previous" strictjson:"required"`
	Occupied     Occupied      `json:"occupied" strictjson:"required"`
}

type Observation struct {
	TaskID  string                        `json:"taskID" strictjson:"required"`
	Ordinal int                           `json:"ordinal" strictjson:"required"`
	Result  *contracts.MaterialDescriptor `json:"result,omitempty"`
	GapCode *string                       `json:"gapCode,omitempty"`
}

// Documents are input set descriptors. Their exact sizes count separately
// from the cumulative cost of the selected members and singleton materials.
type Occupied struct {
	Materials []contracts.MaterialDescriptor `json:"materials" strictjson:"required"`
	Documents []contracts.MaterialDescriptor `json:"documents" strictjson:"required"`
}

type Decision struct {
	Kind    string                         `json:"kind"`
	Reason  string                         `json:"reason,omitempty"`
	IDs     []string                       `json:"ids,omitempty"`
	Results []contracts.MaterialDescriptor `json:"results,omitzero"`
	Through int                            `json:"through,omitempty"`
}

const NoNewWork = "no-new-work"

func NewRequest(s Snapshot) Request {
	return Request{SchemaVersion: 1, PolicyID: "continuation", PolicyVersion: 1, Snapshot: s}
}

func Decide(r Request) (Decision, error) {
	s := r.Snapshot
	expected := NewRequest(s)
	if r.SchemaVersion != expected.SchemaVersion || r.PolicyID != expected.PolicyID ||
		r.PolicyVersion != expected.PolicyVersion || (s.Gate == nil) == (s.Select == nil) {
		return Decision{}, contracts.Invalidf("invalid continuation request")
	}
	if s.Gate != nil {
		return gate(*s.Gate)
	}
	sel := s.Select
	if !sel.validRows() {
		return Decision{}, contracts.Invalidf("invalid continuation observations")
	}
	var budget contracts.MaterialBudget
	if err := sel.Occupied.load(&budget); err != nil {
		return Decision{}, err
	}
	if d, err := gate(sel.Header); err != nil || d.Kind == "stop" {
		return d, err
	}
	return selectRows(sel, &budget)
}

func gate(h Header) (Decision, error) {
	if h.RemainingTasks < 0 || h.RemainingTasks > auditprofile.MaxAuditItemsTotal ||
		h.RemainingRuns < 0 || h.RemainingRuns > auditprofile.MaxAuditItemsTotal*auditprofile.MaxAuditRunAttempts {
		return Decision{}, contracts.Invalidf("invalid continuation capacity")
	}
	// History alone cannot trigger. No new work even at zero capacity is
	// ordinary completion, so this check precedes the budget stop.
	if !h.HasNew {
		return Decision{Kind: "stop", Reason: NoNewWork}, nil
	}
	if h.RemainingTasks == 0 || h.RemainingRuns == 0 {
		return Decision{Kind: "stop", Reason: "task-budget-exhausted"}, nil
	}
	return Decision{Kind: "prepare"}, nil
}

func (s *Selection) validRows() bool {
	if s.Header.HasNew != (len(s.New) != 0) || s.New == nil || s.Previous == nil {
		return false
	}
	seen := map[string]bool{}
	last := 0
	// Previous observations are on the consumed side of the cursor.
	for _, rows := range [][]Observation{s.Previous, s.New} {
		if len(rows) > contracts.MaxSelectedMaterials {
			return false
		}
		for _, row := range rows {
			if row.Ordinal <= last || row.Ordinal > auditprofile.MaxAuditItemsTotal ||
				!contracts.ValidResourceID(row.TaskID) || seen[row.TaskID] ||
				row.Result == nil && row.GapCode == nil ||
				row.Result != nil && row.Result.Validate() != nil {
				return false
			}
			if gap := row.GapCode; gap != nil && (len(*gap) > 128 || !utf8.ValidString(*gap) ||
				strings.TrimSpace(*gap) == "" || strings.ContainsRune(*gap, 0)) {
				return false
			}
			seen[row.TaskID] = true
			last = row.Ordinal
		}
	}
	return true
}

func (o Occupied) load(b *contracts.MaterialBudget) error {
	if o.Materials == nil || o.Documents == nil || len(o.Materials) > contracts.MaxSelectedMaterials ||
		len(o.Documents) > contracts.MaxSelectedMaterials {
		return contracts.Invalidf("invalid occupied materials")
	}
	for _, m := range o.Materials {
		if err := b.Add(m); err != nil {
			return err
		}
	}
	for _, doc := range o.Documents {
		if doc.Validate() != nil || doc.MediaType != "application/json" {
			return contracts.Invalidf("invalid occupied document")
		}
		if err := b.AddSetDocument(doc, doc.SizeBytes); err != nil {
			return err
		}
	}
	return nil
}
