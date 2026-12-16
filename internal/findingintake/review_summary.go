package findingintake

import (
	"context"
	"errors"
	"slices"
	"time"

	artifactpg "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

// ReviewSummary contains only the sections granted to this allocation.
type ReviewSummary struct {
	AsOf       time.Time         `json:"asOf"`
	Scope      string            `json:"scope"`
	Hypotheses *hypothesisCounts `json:"hypotheses,omitempty"`
	Facts      *reviewCounts     `json:"facts,omitempty"`
	Findings   *reviewCounts     `json:"findings,omitempty"`
	Severity   *severityCounts   `json:"severity,omitempty"`
}

type hypothesisCounts struct {
	Total                uint64 `json:"total"`
	Revisions            uint64 `json:"revisions"`
	ChecksWithHypotheses uint64 `json:"checksWithHypotheses"`
	InFinishedChecks     uint64 `json:"inFinishedChecks"`
}

type reviewCounts struct {
	Total          uint64 `json:"total"`
	NeedsReview    uint64 `json:"needsReview"`
	UnassessedInfo uint64 `json:"unassessedInfo"`
	NeedsEvidence  uint64 `json:"needsEvidence"`
	Confirmed      uint64 `json:"confirmed"`
	Rejected       uint64 `json:"rejected"`
	Duplicate      uint64 `json:"duplicate"`
	AnalystRated   uint64 `json:"analystRated"`
}

type severityCounts struct {
	Critical      uint64 `json:"critical"`
	High          uint64 `json:"high"`
	Medium        uint64 `json:"medium"`
	Low           uint64 `json:"low"`
	Informational uint64 `json:"informational"`
	Unknown       uint64 `json:"unknown"`
}

// ReadReviewSummary takes a single repeatable snapshot. Neither the caller
// nor chat parameters supply a Project, owner, filter or record selector.
func (p *CollectionPublisher) ReadReviewSummary(ctx context.Context, grant controlplane.AllocationGrant) (ReviewSummary, error) {
	tools := grant.ReviewSummaryTools
	hypotheses := slices.Contains(tools, contracts.HypothesesSummaryTool)
	facts := slices.Contains(tools, contracts.FactsSummaryTool)
	findings := slices.Contains(tools, contracts.FindingsSummaryTool)
	if grant.Lost || grant.WriteFenced || grant.ReadPolicy != controlplane.ReadCurrentRun || !(hypotheses || facts || findings) {
		return ReviewSummary{}, ErrAccessDenied
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var result ReviewSummary
	err := postgres.InTxWithRetry(ctx, p.pool, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly}, func(tx pgx.Tx) error {
		result = ReviewSummary{Scope: "allProjects"}
		scope, err := currentScope(ctx, tx, grant)
		if err != nil {
			return err
		}
		owner, project := scope.Owner, scope.Project
		result.AsOf = scope.AsOf
		if project != nil {
			result.Scope = "project"
		}
		if hypotheses {
			var h hypothesisCounts
			if err := tx.QueryRow(ctx, reviewHypothesesSQL, owner, project).Scan(&h.Total, &h.Revisions, &h.ChecksWithHypotheses, &h.InFinishedChecks); err != nil {
				return err
			}
			result.Hypotheses = &h
		}
		if facts {
			result.Facts = &reviewCounts{}
		}
		if findings {
			result.Findings, result.Severity = &reviewCounts{}, &severityCounts{}
		}
		if !facts && !findings {
			return nil
		}
		rows, err := tx.Query(ctx, reviewFindingsSQL, owner, project)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var group auditstore.ProjectFindingSummary
			var n uint64
			if err := rows.Scan(&group.State, &group.AnalystVerdict, &group.SeveritySuggestion, &group.AnalystSeverity, &n); err != nil {
				return err
			}
			if err := result.addGroup(group, n); err != nil {
				return err
			}
		}
		return rows.Err()
	})
	if err != nil {
		return ReviewSummary{}, err
	}
	return result, nil
}

func (s *ReviewSummary) addGroup(group auditstore.ProjectFindingSummary, n uint64) error {
	severity := group.PresentationSeverity()
	if severity == auditstore.SeverityInformational && s.Facts != nil {
		if err := s.Facts.add(group, n); err != nil {
			return err
		}
	}
	if s.Findings == nil {
		return nil
	}
	switch severity {
	case auditstore.SeverityCritical:
		s.Severity.Critical += n
	case auditstore.SeverityHigh:
		s.Severity.High += n
	case auditstore.SeverityMedium:
		s.Severity.Medium += n
	case auditstore.SeverityLow:
		s.Severity.Low += n
	case auditstore.SeverityInformational:
		s.Severity.Informational += n
	case "":
		s.Severity.Unknown += n
	default:
		return errors.New("invalid stored finding severity")
	}
	return s.Findings.add(group, n)
}

func (c *reviewCounts) add(group auditstore.ProjectFindingSummary, n uint64) error {
	c.Total += n
	if group.AnalystSeverity != nil {
		c.AnalystRated += n
	}
	switch {
	case group.NeedsReview():
		c.NeedsReview += n
	case group.State == nil || *group.State == auditstore.FindingProposed:
		c.UnassessedInfo += n
	case *group.State == auditstore.FindingConfirmed:
		c.Confirmed += n
	case *group.State == auditstore.FindingRejected:
		c.Rejected += n
	case *group.State == auditstore.FindingNeedsEvidence:
		c.NeedsEvidence += n
	case *group.State == auditstore.FindingDuplicate:
		c.Duplicate += n
	default:
		return errors.New("invalid stored finding state")
	}
	return nil
}

// AssistantScope is bound to the exact live allocation, not to the prompt.
type AssistantScope struct {
	Owner   string
	Project *string
	AsOf    time.Time
}

func currentScope(ctx context.Context, tx pgx.Tx, grant controlplane.AllocationGrant) (AssistantScope, error) {
	var s AssistantScope
	err := tx.QueryRow(ctx, reviewSummaryScopeSQL, grant.AllocationID, grant.StageExecutionID, grant.RunID,
		grant.LogicalAgentName, grant.Namespace, grant.RuntimeAgentID, grant.RuntimeInstanceID).Scan(&s.Owner, &s.Project, &s.AsOf)
	if errors.Is(err, pgx.ErrNoRows) {
		return AssistantScope{}, ErrAccessDenied
	}
	s.AsOf = s.AsOf.UTC()
	return s, err
}

// WithAssistantScope authorizes one selected view. The consumer must read
// through the same bounded read-only transaction, including composed reports.
func (p *CollectionPublisher) WithAssistantScope(ctx context.Context, grant controlplane.AllocationGrant, tool string, read func(context.Context, AssistantScope, postgres.DBTX, *artifactpg.Storage) error) error {
	if grant.Lost || grant.WriteFenced || grant.ReadPolicy != controlplane.ReadCurrentRun || !slices.Contains(grant.AssistantTools, tool) {
		return ErrAccessDenied
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	return postgres.InTxWithRetry(ctx, p.pool, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly}, func(tx pgx.Tx) error {
		scope, err := currentScope(ctx, tx, grant)
		if err != nil {
			return err
		}
		return read(ctx, scope, tx, p.storage)
	})
}
