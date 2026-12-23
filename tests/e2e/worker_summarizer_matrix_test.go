package e2e

import "testing"

func TestWorkerSummarizerHardeningMatrixIsComplete(t *testing.T) {
	matrix := checkCoverageMatrix[symbolCase](t, "worker_summarizer_matrix.yml", coverageRules{
		policy:     []string{"strategy", "accounting", "retention"},
		acceptance: []string{"A1", "A2", "A3", "A4"},
		categories: []string{
			"configuration", "isolation", "lifecycle", "process", "result", "retention",
			"trigger", "usage", "validation",
		},
		faults: []string{
			"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
			"F13", "F14", "F15", "F16",
		},
		gates: []string{"e2e", "hardening", "matrix", "release", "runtime"},
	})
	matrix.missingAcceptance("A3")
	matrix.missingFault("F16")
	matrix.missingCategory("missing category", "validation")
	matrix.duplicateOwner()
	matrix.renamedOwner("renamed owner")
	matrix.missingGate("missing release gate", "release")
}
