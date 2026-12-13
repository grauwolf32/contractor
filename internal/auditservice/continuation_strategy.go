package auditservice

import (
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstrategy"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// Only expose the already eligible rows and their exact materials to the
// policy. Audit keeps ownership of provenance, inputs and the consumed cursor.
func continuationHeader(a auditstore.Audit, sources auditstore.ContinuationSources) auditstrategy.Header {
	return auditstrategy.Header{
		HasNew:         len(sources.New) != 0,
		RemainingTasks: auditstore.RemainingTaskCapacity(a),
		RemainingRuns:  max(0, a.Limits.MaxSubmittedRuns-a.ReservedRunCount),
	}
}

func continuationSelection(header auditstrategy.Header, sources auditstore.ContinuationSources, wantsResults bool, budget *contracts.MaterialBudget, documents []contracts.MaterialDescriptor) auditstrategy.Request {
	return auditstrategy.NewRequest(auditstrategy.Snapshot{Select: &auditstrategy.Selection{
		Header: header, WantsResults: wantsResults,
		New: continuationRows(sources.New), Previous: continuationRows(sources.Previous),
		Occupied: auditstrategy.Occupied{Materials: budget.Materials(), Documents: documents},
	}})
}

func continuationRows(rows []auditstore.ContinuationSource) []auditstrategy.Observation {
	out := make([]auditstrategy.Observation, len(rows))
	for i, r := range rows {
		out[i] = auditstrategy.Observation{TaskID: r.TaskID, Ordinal: r.Ordinal, Result: r.Result, GapCode: r.GapCode}
	}
	return out
}

func continuationStop(d auditstrategy.Decision) auditstore.TaskIntakeResult {
	stop := auditstore.TaskIntakeResult{Complete: true}
	if d.Reason != auditstrategy.NoNewWork {
		stop.GapCode = d.Reason
	}
	return stop
}
