package auditstore

import "time"

// AnalyticsQuery pins the UTC boundary and sort position for a signed continuation.
type AnalyticsQuery struct {
	OwnerID, ProjectID, Group, Order, Facet, Value string
	Days, Limit                                    int
	AsOf                                           time.Time
	BeforeScore, BeforeTie                         string
}

type ReviewWindow struct {
	Incoming      int64    `json:"incoming"`
	Confirmed     int64    `json:"confirmed"`
	Rejected      int64    `json:"rejected"`
	Duplicate     int64    `json:"duplicate"`
	Timed         int64    `json:"timed"`
	MedianSeconds *float64 `json:"medianSeconds,omitempty"`
}

type ReviewDay struct {
	Date     string `json:"date"`
	Incoming int64  `json:"incoming"`
	Reviewed int64  `json:"reviewed"`
}

type ReviewPair struct {
	Suggested string `json:"suggested"`
	Analyst   string `json:"analyst"`
	Count     int64  `json:"count"`
}

type ReviewBucket struct {
	Key      string `json:"key"`
	Name     string `json:"name"`
	Review   int64  `json:"review"`
	Evidence int64  `json:"evidence"`
}

type ReviewIssue struct {
	ID          string     `json:"id"`
	Title       string     `json:"title"`
	ProjectID   string     `json:"projectId"`
	ProjectName string     `json:"projectName"`
	State       string     `json:"state"`
	Suggested   string     `json:"suggested"`
	Analyst     string     `json:"analyst"`
	CreatedAt   time.Time  `json:"createdAt"`
	DecidedAt   *time.Time `json:"decidedAt,omitempty"`
}

type ReviewAnalytics struct {
	Continuation AnalyticsPosition  `json:"-"`
	AsOf         time.Time          `json:"asOf"`
	Current      ReviewWindow       `json:"current"`
	Previous     ReviewWindow       `json:"previous"`
	Review       int64              `json:"review"`
	Evidence     int64              `json:"evidence"`
	Aged         int64              `json:"aged"`
	Priority     int64              `json:"priority"`
	CohortOpen   int64              `json:"cohortOpen"`
	Daily        []ReviewDay        `json:"daily"`
	Matrix       []ReviewPair       `json:"matrix"`
	Ages         []ReviewBucket     `json:"ages"`
	Backlog      []ReviewBucket     `json:"backlog"`
	Projects     []AnalyticsProject `json:"projects"`
	MoreProjects bool               `json:"moreProjects"`
	Selected     int64              `json:"selected"`
	Items        []ReviewIssue      `json:"items"`
}

type EfficiencyWindow struct {
	Contributors int64   `json:"contributors"`
	Checks       int64   `json:"checks"`
	Amount       *string `json:"amount"`
	Partial      int64   `json:"partial"`
	Unavailable  int64   `json:"unavailable"`
	Confirmed    int64   `json:"confirmed"`
	Reviewed     int64   `json:"reviewed"`
	Review       int64   `json:"review"`
	Evidence     int64   `json:"evidence"`
	Estimated    int64   `json:"estimated"`
}

type EfficiencyRow struct {
	Key         string           `json:"key"`
	Name        string           `json:"name"`
	ProjectName string           `json:"projectName"`
	State       string           `json:"state"`
	FinishedAt  *time.Time       `json:"finishedAt,omitempty"`
	Totals      EfficiencyWindow `json:"totals"`
}

type CheckEfficiency struct {
	Continuation AnalyticsPosition  `json:"-"`
	AsOf         time.Time          `json:"asOf"`
	Current      EfficiencyWindow   `json:"current"`
	Previous     EfficiencyWindow   `json:"previous"`
	Unattributed int64              `json:"unattributed"`
	Types        []EfficiencyRow    `json:"types"`
	ByProject    []EfficiencyRow    `json:"byProject"`
	Projects     []AnalyticsProject `json:"projects"`
	MoreProjects bool               `json:"moreProjects"`
	Selected     int64              `json:"selected"`
	Items        []EfficiencyRow    `json:"items"`
}

type AnalyticsProject struct {
	ProjectID string `json:"projectId"`
	Name      string `json:"name"`
}

// AnalyticsPosition is private to the signed transport cursor.
type AnalyticsPosition struct{ Score, Tie string }
