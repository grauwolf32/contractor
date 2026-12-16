package privateartifacts

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	artifactpg "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/evalstore"
	"github.com/grauwolf32/contractor/internal/findingintake"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimewire"
)

const maxAssistantViewBytes = 256 << 10
const assistantRows = 6

type assistantQuery struct {
	Tool       string `json:"tool" strictjson:"required"`
	Days       int    `json:"days,omitempty"`
	Query      string `json:"query,omitempty"`
	Category   string `json:"category,omitempty"`
	Revision   string `json:"revision,omitempty"`
	Experiment string `json:"experiment,omitempty"`
	Page       int    `json:"page,omitempty"`
}

func (q assistantQuery) valid() bool {
	for _, s := range []string{q.Query, q.Category, q.Revision, q.Experiment} {
		if utf8.RuneCountInString(s) > 128 || strings.IndexFunc(s, func(r rune) bool { return !unicode.IsPrint(r) }) >= 0 {
			return false
		}
	}
	if q.Page != 0 {
		if q.Page < 1 || q.Page > 64 || q != (assistantQuery{Tool: q.Tool, Page: q.Page, Revision: q.Revision}) {
			return false
		}
		switch q.Tool {
		case contracts.AssistantFindings, contracts.AssistantFacts, contracts.AssistantHypotheses, contracts.AssistantBreakdown:
			if q.Page == 1 {
				return q.Revision == ""
			}
			n, err := strconv.ParseInt(q.Revision, 10, 64)
			return err == nil && strconv.FormatInt(n, 10) == q.Revision
		}
		return false
	}
	switch q.Tool {
	case contracts.AssistantProjects:
		return q == (assistantQuery{Tool: q.Tool, Query: q.Query})
	case contracts.AssistantMaterials:
		return q.Days == 0 && q.Experiment == ""
	case contracts.AssistantEvals:
		return q == (assistantQuery{Tool: q.Tool, Experiment: q.Experiment}) && (q.Experiment == "" || contracts.ValidResourceID(q.Experiment))
	case contracts.AssistantReview, contracts.AssistantAnalytics, contracts.AssistantReport, contracts.AssistantRuns, contracts.AssistantChecks:
		return q == (assistantQuery{Tool: q.Tool, Days: q.Days}) && (q.Days == 7 || q.Days == 30)
	}
	return false
}

type viewMetric struct {
	Label string `json:"label"`
	Value string `json:"value"`
}
type viewRow struct {
	Cells []string `json:"cells"`
}
type assistantView struct {
	AsOf    time.Time    `json:"asOf"`
	Scope   string       `json:"scope"`
	Note    string       `json:"note"`
	More    bool         `json:"more"`
	Metrics []viewMetric `json:"metrics"`
	Columns []string     `json:"columns"`
	Rows    []viewRow    `json:"rows"`
}

func (v *assistantView) metric(label string, value any) {
	v.Metrics = append(v.Metrics, viewMetric{label, fmt.Sprint(value)})
}

func (v *assistantView) row(values ...string) {
	if len(v.Rows) >= assistantRows {
		v.More = true
		return
	}
	for i, s := range values {
		if utf8.RuneCountInString(s) > 240 {
			values[i] = string([]rune(s)[:239]) + "…"
			v.More = true
		}
	}
	v.Rows = append(v.Rows, viewRow{values})
}

func (h *allocationRPCServer) ReadAssistantView(ctx context.Context, request *pb.AssistantQuery) (*pb.AssistantView, error) {
	var q assistantQuery
	if runtimewire.DecodeDomain(request, &q, 2048, 2048+rpcEnvelopeBytes) != nil || !q.valid() {
		return nil, allocationDomainError(ctx, errInvalidRequest)
	}
	var v assistantView
	err := h.withFindings(ctx, func(ctx context.Context, grant controlplane.AllocationGrant) error {
		return h.owner.dependencies.ProjectFindings.WithAssistantScope(ctx, grant, q.Tool, func(ctx context.Context, s findingintake.AssistantScope, db postgres.DBTX, storage *artifactpg.Storage) error {
			var err error
			v, err = readAssistantView(ctx, s, db, storage, q)
			return err
		})
	})
	if err != nil {
		return nil, allocationDomainError(ctx, err)
	}
	return encodeAllocationResponse(ctx, v, new(pb.AssistantView), maxAssistantViewBytes)
}

func readAssistantView(ctx context.Context, s findingintake.AssistantScope, db postgres.DBTX, storage *artifactpg.Storage, q assistantQuery) (assistantView, error) {
	v := assistantView{AsOf: s.AsOf, Scope: "allProjects", Metrics: []viewMetric{}, Columns: []string{}, Rows: []viewRow{}}
	project := ""
	if s.Project != nil {
		project = *s.Project
		v.Scope = "project"
	}
	switch q.Tool {
	case contracts.AssistantFindings, contracts.AssistantFacts, contracts.AssistantHypotheses, contracts.AssistantBreakdown:
		page, err := s.ReviewPage(ctx, db, q.Tool, q.Page, q.Revision)
		if err != nil {
			return assistantView{}, err
		}
		v.Note = page.Note
		v.More = page.More
		v.Columns = page.Columns
		v.metric("Page", q.Page)
		v.metric("Records", len(page.Rows))
		v.metric("Shortened", page.Shortened)
		if page.Revision != "" {
			v.metric("Snapshot", page.Revision)
		}
		for _, cells := range page.Rows {
			v.Rows = append(v.Rows, viewRow{Cells: cells})
		}
	case contracts.AssistantProjects:
		rows, err := projectstore.NewPostgresStore(db).Directory(ctx, s.Owner, project, q.Query, assistantRows+1)
		if err != nil {
			return assistantView{}, err
		}
		v.Note = "Active projects by most recent update. Evaluations excluded."
		v.Columns = []string{"Project", "Updated UTC"}
		for _, row := range rows {
			v.row(row.Name, dateText(&row.Updated))
		}
	case contracts.AssistantMaterials:
		if project == "" {
			return assistantView{}, errArtifactAccessDenied
		}
		entries, err := storage.Repository(db).MaterialDirectory(ctx, project, q.Query, q.Category, q.Revision, assistantRows+1)
		if err != nil {
			return assistantView{}, err
		}
		v.Note = "Current project materials only. Names and revisions, no file contents."
		v.Columns = []string{"Material", "Category", "Revision"}
		for _, m := range entries {
			v.row(m.Namespace+"/"+m.Name, m.Category, m.Revision)
		}
	case contracts.AssistantEvals:
		if project != "" {
			return assistantView{}, errArtifactAccessDenied
		}
		err := v.leaderboard(ctx, evalstore.NewPostgresStore(db, storage), s.Owner, q.Experiment)
		if err != nil {
			return assistantView{}, err
		}
	default:
		if err := v.activity(ctx, q, s, project, querystore.New(db, storage), runstore.NewPostgresStore(db, storage)); err != nil {
			return assistantView{}, err
		}
	}
	return v, nil
}

func (v *assistantView) leaderboard(ctx context.Context, store *evalstore.Store, owner, experiment string) error {
	p := evalstore.LeaderboardParams{OwnerID: owner, ExperimentID: experiment, Limit: assistantRows}
	if experiment == "" {
		series, err := store.Leaderboard(ctx, p)
		if err != nil {
			return err
		}
		if len(series.Series) == 0 {
			v.Note = "No eligible evaluation series."
			return nil
		}
		p.ExperimentID = series.Series[0].ExperimentID
	}
	page, err := store.Leaderboard(ctx, p)
	if err != nil {
		return err
	}
	v.Note = "One compatible series, latest entries. Pass counts and known USD per variant. Unresolved pairs are not failures."
	v.Columns = []string{"Experiment", "Variant A · passed / USD", "Variant B · passed / USD", "Pairs", "Unresolved", "Priced pairs"}
	v.More = page.HasMore
	for _, e := range page.Entries {
		t := e.Total
		v.row(e.Name, fmt.Sprintf("%s · %d / %s", e.A, t.A.Passed, amount(t.A.Amount)), fmt.Sprintf("%s · %d / %s", e.B, t.B.Passed, amount(t.B.Amount)), strconv.Itoa(t.Count), strconv.Itoa(t.Unresolved), strconv.Itoa(t.Priced))
	}
	return nil
}

func dateText(t *time.Time) string {
	if t == nil {
		return "—"
	}
	return t.UTC().Format("2006-01-02 15:04")
}

func amount(x *string) string {
	if x == nil {
		return "Unknown"
	}
	return *x
}

func durationMS(n *float64) string {
	if n == nil {
		return "Unknown"
	}
	return strconv.FormatFloat(*n, 'f', 0, 64)
}

// Give the model and the UI the same bounded figures as the dashboards.
// Every composed report uses one cutoff and one repeatable-read transaction.
func (v *assistantView) activity(ctx context.Context, q assistantQuery, s findingintake.AssistantScope, project string, audits *querystore.Store, runs *runstore.PostgresStore) error {
	common := auditstore.AnalyticsQuery{OwnerID: s.Owner, ProjectID: project, Days: q.Days, AsOf: s.AsOf, Limit: assistantRows + 1}
	spend := runstore.SpendQuery{OwnerID: s.Owner, ProjectID: project, Days: q.Days, End: s.AsOf, Scope: "project", Group: "project", Order: "spend", Limit: assistantRows + 1}
	v.Note = fmt.Sprintf("%d UTC days through today. Previous period through the same time. ", q.Days)
	if q.Tool == contracts.AssistantRuns {
		failed, err := runs.RunFailures(ctx, runstore.FailureQuery{OwnerID: s.Owner, ProjectID: project, Days: q.Days, AsOf: s.AsOf, Scope: "project", Limit: 2})
		if err != nil {
			return err
		}
		timing := runstore.PerformanceQuery(spend)
		timing.Group, timing.Order = "workflow", "elapsed"
		perf, err := runs.RunPerformance(ctx, timing)
		if err != nil {
			return err
		}
		v.metric("Succeeded", failed.Succeeded)
		v.metric("Failed", failed.Failed)
		v.metric("Cancelled", failed.Cancelled)
		v.metric("Previous failures", failed.PreviousFailed)
		v.metric("Mean ms", durationMS(perf.Current.Elapsed))
		v.metric("P90 ms", durationMS(perf.Current.P90))
		v.metric("Timed", perf.Current.Timed)
		v.metric("Failure USD", amount(failed.Spend.Amount))
		v.metric("Partial prices", failed.Spend.Partial)
		v.metric("Missing prices", failed.Spend.Unavailable)
		v.Columns = []string{"Cause", "Failed", "Known USD"}
		for _, c := range failed.Causes {
			if c.Failed > 0 {
				v.row(c.Key, fmt.Sprint(c.Failed), amount(c.Spend.Amount))
			}
		}
		v.Note += "Finished runs excluding evaluations. Failure spend basis: " + failed.Spend.Basis + "."
		return nil
	}
	if q.Tool == contracts.AssistantChecks || q.Tool == contracts.AssistantReport {
		common.Group, common.Order = "type", "spend"
		c, err := audits.CheckEfficiency(ctx, common)
		if err != nil {
			return err
		}
		v.metric("Completed checks", c.Current.Checks)
		v.metric("Previous checks", c.Previous.Checks)
		if q.Tool == contracts.AssistantChecks {
			v.metric("Known USD", amount(c.Current.Amount))
			v.metric("Partial prices", c.Current.Partial)
			v.metric("Missing prices", c.Current.Unavailable)
			v.metric("Estimated", c.Current.Estimated)
			list, err := audits.List(ctx, auditstore.ListParams{OwnerID: s.Owner, ProjectID: s.Project, VisibleProjects: true, Limit: assistantRows + 1})
			if err != nil {
				return err
			}
			v.Columns = []string{"Check type", "Status", "Deadline UTC", "Updated UTC"}
			v.Note += "Rows show latest checks across all dates."
			for _, a := range list {
				v.row(a.Profile.Name, string(a.State), dateText(a.DeadlineAt), dateText(&a.UpdatedAt))
			}
			return nil
		}
	}
	if q.Tool == contracts.AssistantReview || q.Tool == contracts.AssistantReport {
		common.Group, common.Order = "open", "oldest"
		r, err := audits.ReviewAnalytics(ctx, common)
		if err != nil {
			return err
		}
		v.metric("Needs review", r.Review)
		v.metric("Needs evidence", r.Evidence)
		v.metric("Incoming", r.Current.Incoming)
		v.metric("Decisions", r.Current.Confirmed+r.Current.Duplicate+r.Current.Rejected)
		if q.Tool == contracts.AssistantReview {
			v.metric("Aged 7+ days", r.Aged)
			v.metric("Previous decisions", r.Previous.Confirmed+r.Previous.Duplicate+r.Previous.Rejected)
			v.Note += "Current queue and decision history by period."
			v.Columns = []string{"Period", "Incoming", "Confirmed", "Rejected", "Duplicates"}
			for i, w := range []auditstore.ReviewWindow{r.Current, r.Previous} {
				v.row([]string{"Current", "Previous"}[i], fmt.Sprint(w.Incoming), fmt.Sprint(w.Confirmed), fmt.Sprint(w.Rejected), fmt.Sprint(w.Duplicate))
			}
			return nil
		}
	}
	if q.Tool != contracts.AssistantReport && q.Tool != contracts.AssistantAnalytics {
		return errInvalidRequest
	}
	if project != "" {
		spend.Group = "workflow"
	}
	a, err := runs.RunSpend(ctx, spend)
	if err != nil {
		return err
	}
	v.metric("Known USD", amount(a.Current.Amount))
	v.metric("Previous USD", amount(a.Previous.Amount))
	v.metric("Partial prices", a.Current.Partial)
	v.metric("Missing prices", a.Current.Unavailable)
	v.metric("Estimated USD", amount(a.Estimated))
	v.metric("Previous gaps", a.Previous.Partial+a.Previous.Unavailable)
	if q.Tool == contracts.AssistantReport {
		v.Note += "Report inputs only. No draft saved. Evaluations excluded."
	} else {
		v.metric("Runs", a.Current.Count)
		v.metric("Previous runs", a.Previous.Count)
		v.metric("Failed USD", amount(a.Failed.Amount))
		v.Note += "Known amounts may be partial. Evaluations excluded."
	}
	label := "Project"
	if project != "" {
		label = "Workflow"
	} else {
		v.Note += " Includes standalone runs."
	}
	v.Columns = []string{label, "Runs", "Known USD", "Prev. runs", "Prev. USD", "Price gaps now / prev."}
	for _, r := range a.Items {
		v.row(r.Name, fmt.Sprint(r.Current.Count), amount(r.Current.Amount), fmt.Sprint(r.Previous.Count), amount(r.Previous.Amount), fmt.Sprintf("%d / %d", r.Current.Partial+r.Current.Unavailable, r.Previous.Partial+r.Previous.Unavailable))
	}
	return nil
}
