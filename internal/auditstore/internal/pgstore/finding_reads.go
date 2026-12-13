package pgstore

import (
	"context"
	"errors"
	"fmt"
	"time"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/runlabels"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/jackc/pgx/v5"
)

// ListFindings reads a bounded Audit membership window in creation order.
// FindingPageBasis checks visibility and revisions on both sides of this read.
func (s *QueryStore) ListFindings(ctx context.Context, params auditstore.FindingListParams) ([]auditstore.ProjectFindingSummary, *auditstore.ProjectFindingSummary, error) {
	if params.Limit < 2 {
		return nil, nil, auditstore.ErrInvalid
	}
	if err := validateFindingList(params); err != nil {
		return nil, nil, err
	}
	rows, err := s.db.Query(ctx, listFindingsSQL, params.OwnerID, params.AuditID, params.AfterCreatedAt, params.AfterFindingID, params.Limit)
	if err != nil {
		return nil, nil, fmt.Errorf("list Audit findings: %w", err)
	}
	return readFindingWindow(rows, params.Limit, params.State, params.Verdict, params.NeedsReview, params.Severity, false)
}

// ListOwnerFindings examines one bounded window of canonical Findings in the
// owner's Projects, newest first. Filtered-out candidates still advance the cursor.
func (s *QueryStore) ListOwnerFindings(
	ctx context.Context, params auditstore.OwnerFindingListParams,
) (auditstore.FindingWindow, error) {
	if err := validateOwnerPage(params.OwnerID, params.Limit, params.BeforeCreatedAt, params.BeforeFindingID, nil); err != nil || params.Limit < 2 {
		if err == nil {
			err = auditstore.ErrInvalid
		}
		return auditstore.FindingWindow{}, err
	}
	if !validFindingFilters(params.State, params.Verdict, params.NeedsReview, params.Severity) {
		return auditstore.FindingWindow{}, auditstore.ErrInvalid
	}
	var rows pgx.Rows
	var err error
	if params.EvalOnly {
		if params.ProjectID != "" {
			return auditstore.FindingWindow{}, auditstore.ErrInvalid
		}
		filter := map[string]any{}
		for key, value := range params.EvalFilter {
			switch key {
			case "evalId", "variant", "caseId", "sample":
			default:
				return auditstore.FindingWindow{}, auditstore.ErrInvalid
			}
			if value == "" || len(value) > runlabels.MaxRunMetadataLabelValue {
				return auditstore.FindingWindow{}, auditstore.ErrInvalid
			}
			filter[key] = value
		}
		if params.ManagedOnly {
			filter["managed"] = true
		}
		query := listEvalFindingsSQL
		if _, selected := filter["evalId"]; selected {
			query = listExperimentFindingsSQL
		}
		rows, err = s.db.Query(ctx, query, params.OwnerID, params.BeforeCreatedAt, params.BeforeFindingID, params.Limit, filter)
	} else if len(params.EvalFilter) > 0 || params.ManagedOnly {
		return auditstore.FindingWindow{}, auditstore.ErrInvalid
	} else if params.ProjectID != "" {
		if !contracts.ValidResourceID(params.ProjectID) {
			return auditstore.FindingWindow{}, auditstore.ErrInvalid
		}
		rows, err = s.db.Query(ctx, listProjectFindingsSQL, params.OwnerID, params.ProjectID, params.BeforeCreatedAt, params.BeforeFindingID, params.Limit)
	} else {
		rows, err = s.db.Query(ctx, listOwnerFindingsSQL, params.OwnerID, params.BeforeCreatedAt, params.BeforeFindingID, params.Limit)
	}
	if err != nil {
		return auditstore.FindingWindow{}, fmt.Errorf("list owner findings: %w", err)
	}
	var window auditstore.FindingWindow
	window.Items, window.ContinueBefore, err = readFindingWindow(rows, params.Limit, params.State, params.Verdict, params.NeedsReview, params.Severity, params.EvalOnly)
	return window, err
}

// All lists advance past the last examined candidate even when no matches
// are visible. The final lookahead row belongs to the next window.
func readFindingWindow(rows pgx.Rows, limit int, state *auditstore.FindingState, verdict *auditstore.AnalystVerdict, review bool, severity *auditstore.FindingSeverity, evaluation bool) ([]auditstore.ProjectFindingSummary, *auditstore.ProjectFindingSummary, error) {
	defer rows.Close()
	items := make([]auditstore.ProjectFindingSummary, 0, limit-1)
	var previous auditstore.ProjectFindingSummary
	for examined := 1; rows.Next(); examined++ {
		var visible bool
		row, err := scanProjectFindingSummary(rows, &visible, evaluation)
		if err != nil {
			return nil, nil, err
		}
		if examined == limit {
			rows.Close()
			return items, &previous, rows.Err()
		}
		previous = row
		if visible && row.Matches(state, verdict, review, severity) {
			items = append(items, row)
		}
	}
	return items, nil, rows.Err()
}

func validFindingFilters(state *auditstore.FindingState, verdict *auditstore.AnalystVerdict, review bool, severity *auditstore.FindingSeverity) bool {
	return (state == nil || state.Valid()) && (severity == nil || severity.Valid()) &&
		(verdict == nil || !review && (*verdict == auditstore.VerdictTruePositive || *verdict == auditstore.VerdictFalsePositive))
}

// FindingPageBasis reads both revisions and the statement time in one query.
func (s *QueryStore) FindingPageBasis(
	ctx context.Context, params auditstore.FindingListParams,
) (auditstore.FindingPageBasis, error) {
	var result auditstore.FindingPageBasis
	if err := validateFindingList(params); err != nil {
		return result, err
	}
	err := s.db.QueryRow(ctx, findingPageBasisSQL, params.OwnerID, params.AuditID).
		Scan(&result.AuditRevision, &result.ProjectRevision, &result.AsOf)
	if errors.Is(err, pgx.ErrNoRows) {
		return result, auditstore.ErrNotFound
	}
	return result, err
}

func validateFindingList(params auditstore.FindingListParams) error {
	if !auditstore.ValidFindingIdentity(params.OwnerID, 256) || !auditstore.ValidFindingIdentity(params.AuditID, 256) ||
		!pagelimit.ValidFetch(params.Limit) ||
		(params.AfterCreatedAt == nil) != (params.AfterFindingID == "") ||
		!validFindingFilters(params.State, params.Verdict, params.NeedsReview, params.Severity) {
		return auditstore.ErrInvalid
	}
	return nil
}

func validateOwnerPage(ownerID string, limit int, before *time.Time, id string, states []auditstore.AuditState) error {
	if !auditstore.ValidFindingIdentity(ownerID, 256) || !pagelimit.ValidFetch(limit) ||
		(before == nil) != (id == "") ||
		(before != nil && (before.IsZero() || !auditstore.ValidFindingIdentity(id, 256))) || len(states) > 10 {
		return auditstore.ErrInvalid
	}
	for _, state := range states {
		if !state.Valid() {
			return auditstore.ErrInvalid
		}
	}
	return nil
}

func scanProjectFindingSummary(row pgx.Row, visible *bool, evaluation bool) (auditstore.ProjectFindingSummary, error) {
	var value auditstore.ProjectFindingSummary
	dest := []any{&value.FindingID, &value.ProjectID, &value.Title, &value.TitleTruncated,
		&value.SubjectKind, &value.SubjectKey, &value.SubjectTruncated, &value.SeveritySuggestion,
		&value.State, &value.AnalystVerdict, &value.AnalystSeverity, &value.DuplicateTargetID, &value.Revision, &value.CreatedAt, &value.UpdatedAt, visible}
	var raw []byte
	var source auditstore.FindingEvaluation
	if evaluation {
		dest = append(dest, &source.ReceiptID, &source.ObservedAt, &raw)
	}
	if err := row.Scan(dest...); err != nil {
		return value, err
	}
	if evaluation {
		var attribution struct {
			Managed bool   `json:"managed" strictjson:"required"`
			EvalID  string `json:"evalId" strictjson:"required"`
			Variant string `json:"variant" strictjson:"required"`
			CaseID  string `json:"caseId" strictjson:"required"`
			Sample  string `json:"sample" strictjson:"required"`
		}
		if strictjson.DecodeNonNull(raw, &attribution) != nil || !contracts.ValidResourceID(source.ReceiptID) || source.ObservedAt.IsZero() ||
			max(len(attribution.EvalID), len(attribution.Variant), len(attribution.CaseID), len(attribution.Sample)) > runlabels.MaxRunMetadataLabelValue {
			return value, errors.New("invalid stored Finding evaluation")
		}
		source.Managed, source.EvalID, source.Variant, source.CaseID, source.Sample = attribution.Managed, attribution.EvalID, attribution.Variant, attribution.CaseID, attribution.Sample
		value.Evaluation = &source
	}
	if !contracts.ValidResourceID(value.FindingID) || !contracts.ValidResourceID(value.ProjectID) || value.Revision < 1 || value.Revision > contracts.MaxExactInteger ||
		!utf8.ValidString(value.SubjectKind) || len(value.SubjectKind) > 256 || utf8.RuneCountInString(value.SubjectKind) > 64 ||
		!utf8.ValidString(value.SubjectKey) || len(value.SubjectKey) > 1024 || utf8.RuneCountInString(value.SubjectKey) > 256 ||
		(value.SeveritySuggestion != "" && !auditstore.FindingSeverity(value.SeveritySuggestion).Valid()) ||
		!utf8.ValidString(value.Title) || len(value.Title) > 1024 || utf8.RuneCountInString(value.Title) > 256 ||
		(value.State != nil && !value.State.Valid()) || (value.AnalystVerdict != nil && !value.AnalystVerdict.Valid()) ||
		(value.AnalystSeverity != nil && !value.AnalystSeverity.Valid()) || (value.State == nil) != (value.AnalystVerdict == nil) {
		return value, errors.New("stored Project Finding summary is invalid")
	}
	if value.DuplicateTargetID != nil && (!contracts.ValidResourceID(*value.DuplicateTargetID) || *value.DuplicateTargetID == value.FindingID) {
		return value, errors.New("stored Finding duplicate target is invalid")
	}
	if (auditstore.ProjectFinding{State: value.State, AnalystVerdict: value.AnalystVerdict, AnalystSeverity: value.AnalystSeverity, DuplicateTargetID: value.DuplicateTargetID}).AssessmentShape() != nil {
		return value, errors.New("stored Project Finding summary assessment is invalid")
	}
	return value, nil
}
